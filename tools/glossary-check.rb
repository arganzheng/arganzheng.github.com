#!/usr/bin/env ruby
# tools/glossary-check.rb — validates _data/glossary/*.yml.
#
# Fails on:
#   - a duplicate term within a file
#   - a term or alias that appears in none of its series' posts (same masking
#     as _plugins/glossary.rb: front matter, code fences, inline code, $$…$$,
#     and link URLs stripped; same [A-Za-z0-9_-] boundary on both sides)
#   - a missing full or desc
#
# Fails when the same term has a different `full` across series files,
# except HOMONYMS — terms that genuinely expand differently per series
# (CFG: context-free grammar / control-flow graph / classifier-free
# guidance; AR: all-reduce / autoregressive; ORM: outcome reward model /
# object-relational mapping; A2A: Agent2Agent / all-to-all; TLS: thread-local storage / Transport Layer Security;
# TE: Tensor Expression (TVM) / Transformer Engine (NVIDIA)).
require 'yaml'

HOMONYMS = %w[CFG AR ORM A2A TLS TE OOB].freeze

# Abbreviations too well-known to need a gloss; a file must not contain them.
# Applies to every series yml: the tables only collect abbreviations a working
# programmer wouldn't already know.
WELL_KNOWN = %w[
  AI ML LLM GPT GPU CPU TPU API SDK CLI IDE UI UX OS I/O IO
  RAM SSD HTTP HTTPS URL JSON YAML SQL HTML CSS JS PDF CSV ID
  PR CI CD AMD NVIDIA KV NLP CV RL CUDA UTF-8 XOR
  P99 A/B ABI ACK AOP AOT AST B2B BC BI BLAS CC CLT CRM CSP
  CVE CVSS DFS DMA DOM DTO E2E ELF ERP ETA F64 FAQ FSM GA GC
  GCC GIL HPC IAM IM IPC IR ISA JDK JIT JNI JSONL JVM Jinja
  K8s LAPACK LLVM LOC LRU MKL MPI MPS MSVC NIC NPU NUMA NVMe
  NaN NeurIPS OCR OOM OSS OTA OTel OWASP OpenMP P2P PCI PCIe
  PEP PII PyPI QA QPS RC RCE ROI RPC RPM RPO SaaS SIGSEGV SLA
  SLO SMS SPI SRE SSE TCP TPS TTL UB UCI UTC WARC XML ZMQ gRPC
  venv pdb parquet sdist ndarray KEDA FinOps ARO AIME
  ACL ALU APM AVX AVX2 AVX512 CAS CIMD CRTP CTAD DDL DCO DRA
  DRAM DWARF ECC EPP IIFE ILP JDWP JMM LEGB LSP LU MRO MTBF
  mmap NFC NRVO OAUTH ODR OOT PFC PHB PIX POD PFS PXB RAW
  RPATH RTTI RUNPATH RSS RVO RFC RNG SAE SBPL seccomp SFINAE
  SHM SIMD SOL SONAME SSA stdio TLS TS TUI ulp VPC WAR WAW
].map(&:upcase).freeze

ROOT = File.expand_path('..', __dir__)
BOUND = '[A-Za-z0-9_-]'

def mask_markdown(text)
  s = text.to_s.gsub(/\A---\s*\n.*?\n---\s*\n/m, '')
  s.gsub!(/```.*?```/m) { |m| ' ' * m.length }
  s.gsub!(/`[^`\n]*`/) { |m| ' ' * m.length }
  s.gsub!(/\$\$.*?\$\$/m) { |m| ' ' * m.length }
  s.gsub!(/\]\(([^)\s]*)[^)]*\)/) { |m| ']' + ' ' * (m.length - 1) }
  s
end

def term_re(term)
  /(?<![#{BOUND}])#{Regexp.escape(term)}(?![#{BOUND}])/
end

# series key => [masked bodies in date order]
bodies = Hash.new { |h, k| h[k] = [] }
Dir.glob(File.join(ROOT, '_posts', '*.{md,markdown}')).sort.each do |file|
  src = File.read(file, encoding: 'utf-8')
  next unless src =~ /\A---\s*\n(.*?)\n---\s*\n/m
  fm = Regexp.last_match(1)
  next unless (key = fm[/^series:\s*['"]?([\w-]+)/, 1])
  bodies[key] << mask_markdown(src)
end

failures = []
warnings = []
fulls = Hash.new { |h, k| h[k] = {} }

Dir.glob(File.join(ROOT, '_data', 'glossary', '*.yml')).sort.each do |file|
  key = File.basename(file, '.yml')
  entries = YAML.load_file(file) || []
  seen = {}
  entries.each_with_index do |e, i|
    term = e['term'].to_s
    failures << "#{key}.yml entry #{i}: missing term" if term.empty?
    failures << "#{key}.yml: duplicate term '#{term}'" if seen[term]
    seen[term] = true
    failures << "#{key}.yml '#{term}': missing full" if e['full'].to_s.strip.empty?
    failures << "#{key}.yml '#{term}': missing zh" if e['zh'].to_s.strip.empty?
    failures << "#{key}.yml '#{term}': missing say" if e['say'].to_s.strip.empty?
    failures << "#{key}.yml '#{term}': missing desc" if e['desc'].to_s.strip.empty?
    failures << "#{key}.yml '#{term}': well-known abbreviation, remove it" if WELL_KNOWN.include?(term.to_s.upcase.sub(/ CACHE\z/, ''))

    patterns = ([term] + Array(e['aliases'])).map { |t| term_re(t) }
    found = bodies[key].any? { |body| patterns.any? { |re| body =~ re } }
    failures << "#{key}.yml '#{term}': term and aliases appear in no #{key} post" unless found

    prev = fulls[term]
    full = e['full'].to_s
    failures << "'#{term}' has full '#{prev.keys.first}' in #{prev.values.first} but '#{full}' in #{key}" if !prev.empty? && !prev.key?(full) && !HOMONYMS.include?(term)
    prev[full] ||= key
  end
end

warnings.each { |w| puts "warn: #{w}" }
if failures.empty?
  puts 'glossary-check: ok'
  exit 0
else
  failures.each { |f| puts "FAIL: #{f}" }
  exit 1
end
