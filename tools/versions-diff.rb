# What of an old version (_versions/<slug>/<date>.md) today's posts no longer have: the
# checklist for the `removed` part of _data/compare/<slug>/<date>.yml. Titles and wording are
# matched by program, so read every line before believing it.
#
#   ruby tools/versions-diff.rb <slug>/<date>
module VersionsDiff
  Item = Struct.new(:kind, :title, :section, :file, :text, keyword_init: true)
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

  def self.run(name, root = File.expand_path('..', __dir__))
    text = File.read(File.join(root, '_versions', "#{name}.md"))
    old = text.sub(/\A---\n.*?\n---\n/m, '')
    targets = text[/^version_of: \[(.*)\]/, 1].to_s.scan(/"([^"]+)"/).flatten
    posts = Dir[File.join(root, '_posts', '*.md')].sort.map do |f|
      t = File.read(f)
      slug = File.basename(f, '.md').sub(/\A\d{4}-\d\d-\d\d-/, '')
      { 'title' => t[/^title: *(.*)$/, 1], 'url' => "/#{slug}.html", 'slug' => slug, 'series' => t[/^series: *(\S+)/, 1], 'body' => t, 'items' => items(t) }
    end
    new, others = posts.partition { |p| targets.include?(p['slug']) }
    linked = new.flat_map { |p| p['body'].scan(%r{\]\(/([\w-]+)\.html}).flatten }
    # a recap or a roadmap repeats every post, so it would match everything
    near = posts.select { |p| new.include?(p) || (p['series'] && p['series'] == new.first&.fetch('series')) || linked.include?(p['slug']) }
                .reject { |p| p['slug'] =~ /-series-recap-|roadmap/ }
    others = others.partition { |p| near.include?(p) }.flatten
    compare(items(old), new.flat_map { |p| p['items'] }, others, pool(near))
  end
end

if $PROGRAM_NAME == __FILE__
  abort 'usage: ruby tools/versions-diff.rb <slug>/<date>' unless ARGV.size == 1
  rows = VersionsDiff.run(ARGV[0])
  { 'missing' => '新版没有', 'moved' => '别的文章里有', 'similar' => '可能改写了' }.each do |status, label|
    list = rows.select { |r| r['status'] == status }
    puts "\n#{label}（#{list.size}）"
    list.each { |r| puts "  #{r['kind'].ljust(8)}#{r['title']}#{"  [#{r['section']}]" if r['kind'] != 'section'}#{"  → #{r['to']['url']} #{r['to']['item']}" if r['to']}" }
  end
end
