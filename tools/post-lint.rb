# What would abort the site build or leave a dead link, found without building (a few seconds
# for the whole site; the build takes minutes on a slow machine). For every post, old version,
# draft, deck and moment:
#   - front matter is valid YAML and names an existing layout
#   - the body parses as Liquid with Jekyll's tags, and every `{% include %}` file exists
#   - `](/slug.html)` names a page and `](/img/…)` a file
# #fragments and links written by layouts need the built site: tools/check.sh (full) / CI.
#
#   ruby tools/post-lint.rb            # everything
#   ruby tools/post-lint.rb <file>…    # only these
require 'jekyll'

ROOT = File.expand_path('..', __dir__)
Dir.chdir(ROOT)
Liquid::Template.error_mode = :lax # syntax warnings are the build's business; errors still raise

FRONT = /\A---\s*\n(.*?)\n(?:---|\.\.\.)\s*$\n?/m
all = Dir['{_posts,_versions,_drafts,slides,moments}/**/*.{md,markdown}'].sort
files = ARGV.empty? ? all : ARGV
layouts = Dir['_layouts/*'].map { |f| File.basename(f, '.*') }
includes = Dir.chdir('_includes') { Dir['**/*'] }

pages = Dir['*.{html,md}'].map { |f| "/#{File.basename(f, '.*')}.html" }
pages += Dir['{_posts,_drafts}/**/*.{md,markdown}'].map { |f| "/#{File.basename(f, '.*').sub(/\A\d{4}-\d\d-\d\d-/, '')}.html" }
pages += Dir['slides/*.md'].map { |f| "/slides/#{File.basename(f, '.md')}.html" }
pages += Dir['admin/**/*.{html,md}'].map { |f| "/#{f.sub(/\.\w+\z/, '')}.html" }
pages += ['/series.html'] # _plugins/series_pages.rb
pages = pages.to_h { |p| [p, true] }

bad = 0
files.each do |f|
  text = File.read(f, encoding: 'utf-8')
  say = ->(msg) { bad += 1; puts "#{f}: #{msg}" }
  front = text[FRONT, 1]
  body = text.sub(FRONT, '')
  if front
    begin
      data = SafeYAML.load(front) || {}
      say.call('front matter is not a mapping') unless data.is_a?(Hash)
      layout = data.is_a?(Hash) && data['layout']
      say.call("no layout named #{layout}") if layout && layout != 'none' && !layouts.include?(layout)
    rescue StandardError, SyntaxError => e
      say.call("front matter: #{e.message.lines.first.strip}")
    end
  elsif f.start_with?('_posts/')
    say.call('no front matter')
  end
  begin
    Liquid::Template.parse(body, line_numbers: true)
  rescue Liquid::Error => e
    say.call(e.message)
  end
  prose = body.gsub(/\{%-?\s*raw\s*-?%\}.*?\{%-?\s*endraw\s*-?%\}/m, '')
              .gsub(/^[ \t>]*(`{3,}|~{3,}).*?^[ \t>]*\1[`~]*[ \t]*$/m, '').gsub(/(`+)(?!`).*?(?<!`)\1(?!`)/, '')
  prose.scan(/\{%-?\s*include\s+([\w.\/-]+)/) { |(i)| say.call("no include named #{i}") unless includes.include?(i) }
  next if f.start_with?('_versions/') # links in old versions are allowed to have died
  prose.scan(/\]\((\/[^)\s#?]+)/).flatten.uniq.each do |link|
    if link.start_with?('/img/')
      say.call("no such file: #{link}") unless File.file?(".#{URI.decode_www_form_component(link)}")
    elsif link.end_with?('.html') && !link.start_with?('/versions/')
      say.call("no such page: #{link}") unless pages[link]
    end
  end
end
puts "#{files.size} files, #{bad} problems"
exit(bad.zero? ? 0 : 1)
