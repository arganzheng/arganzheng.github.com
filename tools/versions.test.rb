require 'minitest/autorun'
require 'jekyll'
require 'tmpdir'
require 'open3'
require 'json'
require_relative '../_plugins/versions'
require_relative 'versions-diff'

# Git hooks run with GIT_DIR (and friends) set. Inherited, they would make the throwaway repo's
# `git init` / `git commit` below write to the real repository instead.
GIT_CLEAN = %w[GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_PREFIX].to_h { |k| [k, nil] }.freeze

class VersionsTest < Minitest::Test
  OLD = <<~MD
    ## 一、调度

    ![两个请求排队](/img/in-post/queue.svg)

    ```mermaid
    %% 图：一轮调度
    flowchart LR
    ```

    ```python
    ## not a heading
    ```

    | a | b |
    |---|---|
    | 1 | 2 |

    Table: 调度参数

    ### 1.2 抢占与重算
  MD

  def rows(old, new, others = [], pool = nil)
    VersionsDiff.compare(VersionsDiff.items(old), VersionsDiff.items(new), others, pool).to_h { |r| [r['title'], r] }
  end

  def test_items_in_reading_order
    assert_equal [%w[section 一、调度], %w[figure 两个请求排队], %w[figure 一轮调度], %w[table 调度参数], ['section', '1.2 抢占与重算']],
                 VersionsDiff.items(OLD).map { |i| [i.kind, i.title] }
  end

  def test_numbering_is_ignored_and_the_rest_is_missing
    r = rows(OLD, "## 三、调度\n")
    assert_equal 'kept', r['一、调度']['status']
    assert_equal 'missing', r['调度参数']['status']
  end

  def test_same_file_is_kept_and_other_posts_are_named
    other = { 'title' => 'B', 'url' => '/b.html', 'items' => VersionsDiff.items("### 3. 抢占与重算\n") }
    r = rows(OLD, "![新标题](/img/in-post/queue.svg)\n", [other])
    assert_equal 'kept', r['两个请求排队']['status']
    assert_equal ['moved', '/b.html'], [r['1.2 抢占与重算']['status'], r['1.2 抢占与重算']['to']['url']]
  end

  def test_rewritten_section_points_at_the_closest_one
    text = '调度器先看等待队列里的请求，再按预算分配本轮的词元，显存不够时抢占最后来的那个请求并把它放回队首等待重算。'
    post = lambda do |body|
      { 'title' => 'N', 'url' => '/n.html', 'items' => VersionsDiff.items(body) }
    end
    pool = VersionsDiff.pool([post.call("## 谁先跑\n\n#{text}多写一句。\n\n## 量化\n\n把权重从十六位压到四位，精度损失由校准集估计，和前面讲的内容完全无关。\n")])
    r = rows("## 队列与抢占\n\n#{text}\n\n## 采样\n\n温度越高分布越平，核采样只保留累计概率最大的那些候选，然后重新归一化再抽取。\n", '', [], pool)
    assert_equal ['similar', '谁先跑'], [r['队列与抢占']['status'], r['队列与抢占']['to']['item']]
    assert_equal 'missing', r['采样']['status']
  end

  Site = Struct.new(:source, :data)

  def test_compare_data_is_checked
    Dir.mktmpdir do |d|
      FileUtils.mkdir_p("#{d}/img/versions/a/2026-01-02/compare")
      File.write("#{d}/img/versions/a/2026-01-02/compare/x-new.webp", '')
      change = { 'title' => 't', 'new' => 'x-new.webp', 'what' => 'w', 'why' => 'y' }
      removed = { 'item' => 'i', 'status' => '挪走', 'why' => 'y' }
      data = ->(c, r) { Versions.compare_data(Site.new(d, { 'compare' => { 'a' => { '2026-01-02' => { 'changes' => [c], 'removed' => [r] } } } }), 'a', '2026-01-02') }
      assert_equal [{ 'status' => '挪走', 'count' => 1 }], data.call(change, removed)['counts']
      assert_raises(RuntimeError) { data.call(change.merge('old' => 'gone.webp'), removed) }
      assert_raises(RuntimeError) { data.call(change, removed.merge('status' => '其他')) }
      text_only = change.reject { |k, _| k == 'new' }
      assert data.call(text_only, removed)
      assert_raises(RuntimeError) { data.call(text_only.merge('old' => 'x-new.webp'), removed) }
      pruned = { 'shots_removed' => 'abc', 'changes' => [change.merge('new' => 'gone.webp')] }
      assert Versions.compare_data(Site.new(d, { 'compare' => { 'a' => { '2026-01-02' => pruned } } }), 'a', '2026-01-02')
      assert_nil Versions.compare_data(Site.new(d, {}), 'a', '2026-01-02')
    end
  end

  # tools/versions.py in a throwaway repository: save, edit the figure, sync, restore, retire
  def test_save_sync_restore_retire
    Dir.mktmpdir do |d|
      sh = lambda do |*cmd|
        out, st = Open3.capture2e(GIT_CLEAN.merge('BLOG_ROOT' => d), *cmd, chdir: d)
        assert st.success?, "#{cmd.join(' ')}\n#{out}"
        out
      end
      tool = ->(*a) { sh.call('python3', File.expand_path('versions.py', __dir__), *a) }
      commit = -> { sh.call('git', 'add', '-A'); sh.call('git', '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'x') }
      FileUtils.mkdir_p(%W[#{d}/_posts #{d}/img/in-post])
      post = "#{d}/_posts/2026-01-02-a.md"
      v1 = "---\ntitle: A\n---\n\n![q](/img/in-post/q.svg) ![k](/img/in-post/k.svg)\n"
      File.write(post, v1)
      File.write("#{d}/img/in-post/q.svg", 'old')
      File.write("#{d}/img/in-post/k.svg", 'keep')
      sh.call('git', 'init', '-q')
      commit.call
      tool.call('save', 'a', '--note', 'n')
      snap = Dir["#{d}/_versions/a/*.md"].first
      refute_nil snap
      name = File.basename(snap, '.md')
      File.write(post, "---\ntitle: A2\n---\n")
      File.delete("#{d}/img/in-post/q.svg")
      commit.call
      _, st = Open3.capture2e({ 'BLOG_ROOT' => d }, 'python3', File.expand_path('versions.py', __dir__), 'check')
      refute st.success?
      tool.call('sync')
      tool.call('check')
      assert_equal ["#{d}/img/versions/a/#{name}/in-post/q.svg"], Dir["#{d}/img/versions/**/*.svg"]
      tool.call('restore', "a/#{name}")
      assert_equal v1, File.read(post)
      assert_equal 'old', File.read("#{d}/img/in-post/q.svg")
      assert_equal 2, Dir["#{d}/_versions/a/*.md"].size
      commit.call
      tool.call('retire', 'a', '--note', '下线')
      refute File.exist?(post)
      tool.call('restore', "a/#{name}")
      assert_equal v1, File.read(post)
    end
  end
end
