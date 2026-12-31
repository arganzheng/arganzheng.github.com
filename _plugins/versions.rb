# Old versions of posts (旧版): `_versions/<slug>/<YYYY-MM-DD>.md`, a Jekyll
# collection (_config.yml `collections.versions`) written by tools/versions.py.
# A file is the post exactly as it was, plus these front-matter keys:
#
#   version_of:     [slug, …]   today's posts that replaced it; [] = taken offline
#   version_slug:   its own slug at that time
#   version_date / version_commit / version_source / version_note
#
# Pages:
#   /versions/<slug>/<date>.html          the old text (layout `version`)
#   /versions/<slug>/<date>/compare.html  what changed, item by item, and where the
#                                         removed parts went (layout `version-compare`);
#                                         only when _data/compare/<slug>/<date>.yml exists
#   /versions/                            list of all of them (versions.html)
# None of them is in site.posts (home, series, tags, search, feed) or the sitemap,
# and all are noindex. Each current post gets `page.versions` (newest first) for the
# author-only 历史版本 link in _includes/post-meta.html.
#
# A figure edited or deleted after the snapshot is kept as
# img/versions/<slug>/<date>/<path under img/>; the source keeps the original path
# and the build points at that copy when there is one.
#
# _data/compare/<slug>/<date>.yml (written by hand; every text is Markdown):
#   changes:  [{ title, old, new, what, why }]   old / new: file names in
#             img/versions/<slug>/<date>/compare/; leave `old` out for something new,
#             both out for an item that needs no picture
#   shots_removed: <commit>   the screenshots were deleted to save space; the commit still
#             has them, and the page shows the text only
#   removed:  [{ item, status, to, why }]        status: one of STATUS
require 'cgi'
require_relative 'wikilinks'

module Versions
  IMG = %r{/img/(?!versions/)([^\s()"'<>?#]+)}
  ANIM = /\{%-?\s*include\s+anim\.html\s+name="([^"]+)"\s+title="([^"]*)"\s*-?%\}/

  # Before Liquid: saved copies of figures, animations without `asset_v` (it aborts the
  # build on a file that is gone), and wikilinks whose target may no longer exist.
  def self.prepare(content, site, slug, date, path)
    text = content.gsub(ANIM) do
      %(![#{$2}](/img/in-post/#{$1}.svg){: data-steps="/img/in-post/#{$1}.steps.json"})
    end
    text = text.gsub(IMG) do |ref|
      File.file?(File.join(site.source, 'img', 'versions', slug, date, $1)) ? "/img/versions/#{slug}/#{date}/#{$1}" : ref
    end
    source = WikiLinks.build_record(path, site, {})
    index = WikiLinks.index_for(site)
    WikiLinks.tokenize(text).map do |token|
      next token.raw unless token.type == :wikilink

      begin
        r = WikiLinks.resolve(token, source, index)
        url = r.record.doc&.url
        url = "#{url}##{r.heading_id}" if url && r.heading_id
        url ? %(<a class="wikilink" href="#{CGI.escapeHTML(url)}">#{CGI.escapeHTML(r.display)}</a>) : CGI.escapeHTML(r.display)
      rescue Jekyll::Errors::FatalException
        CGI.escapeHTML(token.label || token.target)
      end
    end.join
  end

  def self.docs(site)
    site.collections['versions']&.docs || []
  end

  STATUS = %w[漏了 挪走 合并 删了].freeze

  # _data/compare/<slug>/<date>.yml, checked: a wrong file name or status stops the build.
  def self.compare_data(site, slug, date)
    data = site.data.dig('compare', slug, date) or return
    where = "_data/compare/#{slug}/#{date}.yml"
    folder = "/img/versions/#{slug}/#{date}/compare/"
    (data['changes'] || []).each do |c|
      raise "#{where}: 「#{c['title']}」 needs title, what and why, and new when there is old" unless %w[title what why].all? { |k| c[k] } && (c['new'] || !c['old'])

      next if data['shots_removed']

      [c['old'], c['new']].compact.each do |f|
        raise "#{where}: no such file #{folder}#{f}" unless File.file?(File.join(site.source, folder, f))
      end
    end
    (data['removed'] || []).each do |r|
      raise "#{where}: 「#{r['item']}」 needs item, why and a status of #{STATUS.join(' / ')}" unless r['item'] && r['why'] && STATUS.include?(r['status'])
    end
    data.merge('folder' => folder, 'counts' => STATUS.map { |s| { 'status' => s, 'count' => (data['removed'] || []).count { |r| r['status'] == s } } }.reject { |c| c['count'].zero? })
  end

  def self.setup(site)
    by_slug = site.posts.docs.reject { |p| p.data['published'] == false || p.data['visibility'] == 'private' }
                  .to_h { |p| [File.basename(p.url, '.html'), p] }
    all = docs(site).map do |doc|
      slug, date = doc.url.sub(%r{\A/versions/}, '').sub(/\.html\z/, '').split('/', 2)
      targets = Array(doc.data['version_of']).filter_map { |s| by_slug[s] }
      # the snapshot keeps the post's own front matter; these keys would act on today's site
      %w[redirect_from redirect_to comments_path series].each { |k| doc.data.delete(k) }
      compare = compare_data(site, slug, date)
      info = {
        'slug' => slug, 'date' => date, 'title' => doc.data['title'], 'url' => doc.url,
        'compare' => compare && "/versions/#{slug}/#{date}/compare.html", 'note' => doc.data['version_note'],
        'commit' => doc.data['version_commit'], 'source' => doc.data['version_source'],
        'posts' => targets.map { |p| { 'title' => p.data['title'], 'url' => p.url } }, 'data' => compare
      }
      doc.data.merge!('layout' => 'version', 'sitemap' => false, 'noindex' => true, 'version' => info)
      targets.each { |p| (p.data['versions'] ||= []) << info }
      info
    end
    unknown = (site.data['compare'] || {}).flat_map { |s, h| h.keys.map { |d| [s, d] } } - all.map { |v| [v['slug'], v['date']] }
    raise "_data/compare: no such version #{unknown.map { |u| u.join('/') }.join(', ')}" unless unknown.empty?

    by_slug.each_value { |p| p.data['versions'] = p.data['versions'].sort_by { |v| v['date'] }.reverse if p.data['versions'] }
    site.data['versions'] = all.sort_by { |v| [v['date'], v['slug']] }.reverse
  end

  class Generator < Jekyll::Generator
    safe true

    def generate(site)
      (site.data['versions'] || []).select { |v| v['compare'] }.each do |v|
        page = Jekyll::PageWithoutAFile.new(site, site.source, "versions/#{v['slug']}/#{v['date']}", 'compare.html')
        page.content = ''
        page.data = { 'layout' => 'version-compare', 'title' => "改前 / 改后：#{v['title']}", 'visibility' => 'private',
                      'noindex' => true, 'sitemap' => false, 'version' => v }
        site.pages << page
      end
    end
  end
end

Jekyll::Hooks.register(:site, :post_read) { |site| Versions.setup(site) }

Jekyll::Hooks.register :versions, :pre_render do |doc, _payload|
  v = doc.data['version']
  doc.content = Versions.prepare(doc.content, doc.site, v['slug'], v['date'], doc.path)
end
