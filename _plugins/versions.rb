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
#   /versions/<slug>/<date>/compare.html  old | new side by side + the list of
#                                         sections / figures / tables the new posts
#                                         no longer have (layout `version-compare`)
#   /versions/                            list of all of them (versions.html)
# None of them is in site.posts (home, series, tags, search, feed) or the sitemap,
# and all are noindex. Each current post gets `page.versions` (newest first) for the
# author-only 历史版本 link in _includes/post-meta.html.
#
# A figure edited or deleted after the snapshot is kept as
# img/versions/<slug>/<date>/<path under img/>; the source keeps the original path
# and the build points at that copy when there is one.
require 'cgi'
require_relative 'wikilinks'

module Versions
  Item = Struct.new(:kind, :title, :section, :file, :text, keyword_init: true)
  IMG = %r{/img/(?!versions/)([^\s()"'<>?#]+)}
  ANIM = /\{%-?\s*include\s+anim\.html\s+name="([^"]+)"\s+title="([^"]*)"\s*-?%\}/

  def self.normalize(text)
    text.to_s.gsub(/!?\[([^\]]*)\]\([^)]*\)/, '\1').gsub(/\{:[^}]*\}/, '')
        .gsub(/[`*_$\s]/, '').sub(/\A(?:第?[\d〇零一二三四五六七八九十]+(?:[.．][\d]+)*(?:[、.．:：)）章节]|(?=\D)))+/, '').downcase
  end

  # Sections (h2-h4), figures (images, Mermaid, animations) and captioned tables,
  # in reading order. Text inside other code fences is not looked at.
  def self.items(markdown)
    out = []
    section = nil
    fence = nil
    heading = nil
    rows = +''
    markdown.to_s.each_line do |raw|
      line = raw.chomp.sub(/\A(?:> ?)+/, '')
      heading.text << raw if heading && line !~ /\A\#{2,4}\s/
      if fence
        fence[:text] << raw
        if line =~ /\A\s*#{Regexp.escape(fence[:mark])}+\s*\z/
          out << Item.new(kind: 'figure', title: fence[:title] || 'Mermaid 图', section: section, text: fence[:text]) if fence[:mermaid]
          fence = nil
        elsif fence[:mermaid] && line =~ /\A\s*%%\s*(?:图|表)?\s*\d*\s*[:：]\s*(.+?)\s*\z/
          fence[:title] ||= $1
        end
        next
      end
      if line =~ /\A\s*(`{3,}|~{3,})\s*(\w*)/
        fence = { mark: $1, mermaid: $2 == 'mermaid', text: +'' }
        next
      end
      if line =~ /\A(\#{2,4})\s+(.+?)\s*#*\s*\z/
        section = plain($2)
        out << (heading = Item.new(kind: 'section', title: section, text: +''))
        next
      end
      line.scan(ANIM) { |name, title| out << Item.new(kind: 'figure', title: title, section: section, file: "#{name}.svg") }
      line.scan(/!\[([^\]]*)\]\(([^)\s]+)/) do |alt, src|
        out << Item.new(kind: 'figure', title: alt, section: section, file: File.basename(src))
      end
      line.scan(/<img\b[^>]*>/) do |tag|
        src = tag[/\bsrc="([^"]+)"/, 1] or next
        out << Item.new(kind: 'figure', title: tag[/\balt="([^"]*)"/, 1].to_s, section: section, file: File.basename(src))
      end
      rows = +'' if line.start_with?('|') && rows.end_with?("\n\n")
      rows << raw if line.start_with?('|') || (line.empty? && !rows.empty?)
      out << Item.new(kind: 'table', title: plain($1), section: section, text: rows.dup) if line =~ /\A(?:Table|表)\s*\d*\s*[:：]\s*(.+?)\s*\z/
    end
    out
  end

  def self.plain(text)
    text.gsub(/\{:[^}]*\}/, '').gsub(/\[\^[^\]]*\]/, '').gsub(/!?\[([^\]]*)\]\([^)]*\)/, '\1').gsub(/\*\*|`/, '').strip
  end

  # Words and CJK bigrams of an item; `weights` (idf) makes the rare ones count most.
  def self.terms(item)
    text = "#{item.title} #{item.text}".gsub(%r{\]\([^)]*\)|https?://\S+}, ' ').downcase
    (text.scan(/[a-z_][a-z0-9_.]+|\d[\d.,]*/) + text.scan(/\p{Han}+/).flat_map { |s| s.chars.each_cons(2).map(&:join) }).uniq
  end

  SIMILAR = 0.2 # idf-weighted cosine; rewritten passages score above it, unrelated ones below

  # Candidates for "rewritten": every item of `posts`, with its terms (`cache` keeps them between calls).
  def self.pool(posts, cache = {})
    list = posts.flat_map do |p|
      p['items'].map { |i| { kind: i.kind, title: i.title, file: i.file, post: p, terms: cache[i.object_id] ||= terms(i).to_h { |t| [t, true] } } }
    end
    df = Hash.new(0)
    list.each { |c| c[:terms].each_key { |t| df[t] += 1 } }
    weights = Hash.new { |h, t| h[t] = Math.log((list.size + 2.0) / (df[t] + 1)) }
    list.each { |c| c[:norm] = Math.sqrt(c[:terms].keys.sum { |t| weights[t] }) }
    { list: list, weights: weights }
  end

  def self.closest(item, pool)
    mine = terms(item)
    norm = Math.sqrt(mine.sum { |t| pool[:weights][t] })
    return if norm.zero?

    best, score = pool[:list].select { |c| c[:kind] == item.kind && c[:norm].positive? }
                             .map { |c| [c, mine.sum { |t| c[:terms].key?(t) ? pool[:weights][t] : 0.0 } / (norm * c[:norm])] }.max_by(&:last)
    # a bare heading or an image has only its title: one shared word is not a match
    best if best && score >= (mine.size < 20 ? 0.32 : SIMILAR)
  end

  # What became of every item of an old version:
  #   'kept'    the new posts have it (same section / figure title, or same image file)
  #   'moved'   another post has it → 'to' => { title, url, item, file }
  #   'similar' no such title or file, but this passage of the pool reads much the same → 'to'
  #   'missing' none of these
  # `others`: [{ 'title', 'url', 'items' }], nearest first (same series before the rest).
  def self.compare(old, new_items, others, pool = nil)
    lookup = lambda do |list|
      titles = Hash.new { |h, k| h[k] = {} }
      files = {}
      list.each do |i|
        titles[i.kind][normalize(i.title)] = true
        files[i.file] = true if i.file
      end
      [titles, files]
    end
    has = lambda do |item, (titles, files)|
      key = normalize(item.title)
      (item.file && files[item.file]) || (!key.empty? && titles[item.kind].key?(key))
    end
    current = lookup.call(new_items)
    rest = others.map { |o| [o, lookup.call(o['items'])] }
    # 「小结」「参考资料」 exist everywhere: finding one elsewhere does not mean it moved there
    common = Hash.new(0)
    others.each { |o| o['items'].select { |i| i.kind == 'section' }.map { |i| normalize(i.title) }.uniq.each { |t| common[t] += 1 } }
    old.map do |item|
      row = { 'kind' => item.kind, 'title' => item.title, 'section' => item.section, 'file' => item.file }
      next row.merge('status' => 'kept') if has.call(item, current)

      hit = rest.find { |_, l| has.call(item, l) } unless item.kind == 'section' && common[normalize(item.title)] > 2
      next row.merge('status' => 'moved', 'to' => { 'title' => hit[0]['title'], 'url' => hit[0]['url'], 'item' => item.title, 'file' => item.file }) if hit

      near = pool && closest(item, pool)
      next row.merge('status' => 'missing') unless near

      row.merge('status' => 'similar', 'to' => { 'title' => near[:post]['title'], 'url' => near[:post]['url'], 'item' => near[:title], 'file' => near[:file] })
    end
  end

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

  def self.setup(site)
    posts = site.posts.docs.reject { |p| p.data['published'] == false || p.data['visibility'] == 'private' }
    by_slug = posts.to_h { |p| [File.basename(p.url, '.html'), p] }
    items = Hash.new { |h, p| h[p] = Versions.items(p.content) }
    entry = ->(p) { { 'title' => p.data['title'], 'url' => p.url, 'items' => items[p] } }
    cache = {}
    all = docs(site).map do |doc|
      slug, date = doc.url.sub(%r{\A/versions/}, '').sub(/\.html\z/, '').split('/', 2)
      targets = Array(doc.data['version_of']).filter_map { |s| by_slug[s] }
      series = doc.data['series'] || targets.first&.data&.fetch('series', nil)
      # the snapshot keeps the post's own front matter; these keys would act on today's site
      %w[redirect_from redirect_to comments_path series].each { |k| doc.data.delete(k) }
      old_items = Versions.items(doc.content)
      others = (posts - targets).partition { |p| series && p.data['series'] == series }.flatten
                                .map(&entry)
      # where a rewritten passage may be now: the new posts, their series and the posts they link to
      # (a recap or a roadmap repeats every post, so it would match everything)
      linked = targets.flat_map { |p| p.content.scan(%r{\]\(/([\w-]+)\.html}).flatten }.uniq
      near = posts.select { |p| targets.include?(p) || (series && p.data['series'] == series) || linked.include?(File.basename(p.url, '.html')) }
                  .reject { |p| p.url =~ /-series-recap-|roadmap/ }
      pool = Versions.pool(near.map(&entry), cache)
      rows = Versions.compare(old_items, targets.flat_map { |p| items[p] }, others, pool)
      info = {
        'slug' => slug, 'date' => date, 'title' => doc.data['title'], 'url' => doc.url,
        'compare' => "/versions/#{slug}/#{date}/compare.html", 'note' => doc.data['version_note'],
        'commit' => doc.data['version_commit'], 'source' => doc.data['version_source'],
        'posts' => targets.map { |p| { 'title' => p.data['title'], 'url' => p.url } },
        'items' => rows, 'missing' => rows.count { |r| r['status'] == 'missing' }
      }
      doc.data.merge!('layout' => 'version', 'sitemap' => false, 'noindex' => true, 'version' => info)
      targets.each { |p| (p.data['versions'] ||= []) << info }
      info
    end
    posts.each { |p| p.data['versions'] = p.data['versions'].sort_by { |v| v['date'] }.reverse if p.data['versions'] }
    site.data['versions'] = all.sort_by { |v| [v['date'], v['slug']] }.reverse
  end

  class Generator < Jekyll::Generator
    safe true

    def generate(site)
      (site.data['versions'] || []).each do |v|
        page = Jekyll::PageWithoutAFile.new(site, site.source, "versions/#{v['slug']}/#{v['date']}", 'compare.html')
        page.content = ''
        # the other snapshots of the same posts, for the 版本 menu
        urls = v['posts'].map { |p| p['url'] }
        siblings = site.data['versions'].select { |o| o['slug'] == v['slug'] || (o['posts'].map { |p| p['url'] } & urls).any? }
        page.data = { 'layout' => 'version-compare', 'title' => "新旧对比：#{v['title']}", 'visibility' => 'private',
                      'noindex' => true, 'sitemap' => false, 'version' => v,
                      'siblings' => siblings.map { |o| o.slice('date', 'title', 'compare') } }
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
