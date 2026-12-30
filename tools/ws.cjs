// The `ws` module, for the scripts that talk to Chrome over CDP: this checkout's node_modules,
// else the main checkout's (a linked worktree has none).
const path = require('path');
const { execFileSync } = require('child_process');
try { module.exports = require('ws'); } catch (e) {
  if (e.code !== 'MODULE_NOT_FOUND') throw e;
  try {
    const git = execFileSync('git', ['rev-parse', '--git-common-dir'], { cwd: __dirname, encoding: 'utf8' }).trim();
    module.exports = require(path.resolve(__dirname, git, '..', 'node_modules', 'ws'));
  } catch { console.error('module `ws` not found: run `npm install` in the blog checkout'); process.exit(1); }
}
