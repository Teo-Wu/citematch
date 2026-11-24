//! Builds a Tantivy index from the document chunks that the index stage
//! (`stages/BuildIndex.py`, through `write_index_docs` in
//! `citematch.storage.index_cache`) writes.
//!
//! The schema comes purely from `<docs>/schema.json`. Every `*.jsonl.gz` chunk
//! holds lines `{"work_id": "W123", "fields": {name: [value, ...]}}`. Chunks
//! are read in sorted order; if a work id occurs more than once, the last
//! occurrence wins. Pass 1 collects `(id, file, line)` triples to find the
//! losers; pass 2 decodes in parallel and feeds one shared `IndexWriter`.
//! The writer uses `--threads` threads both for indexing and for merging
//! segments; tantivy would otherwise merge on only four threads.
//! Pass 2 reports its progress on standard error at every full percent of the
//! works, with a rough estimate of the time left; the commit and the final
//! merges that follow have no such estimate and are only announced.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use serde_json::Value;
use tantivy::schema::{
    BytesOptions, Field, IndexRecordOption, NumericOptions, Schema, TextFieldIndexing,
    TextOptions,
};
use tantivy::tokenizer::{
    LowerCaser, RawTokenizer, RemoveLongFilter, SimpleTokenizer, TextAnalyzer,
    WhitespaceTokenizer,
};
use tantivy::indexer::IndexWriterOptions;
use tantivy::{Index, IndexWriter, TantivyDocument};

#[derive(Parser)]
#[command(about = "Build a Tantivy index from prepared document chunks")]
struct Args {
    /// Directory with schema.json and the *.jsonl.gz chunks.
    #[arg(long)]
    docs: PathBuf,
    /// Directory that receives the index (must not hold an index yet).
    #[arg(long)]
    out_dir: PathBuf,
    /// Number of decoding threads and of indexing threads.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Total heap of the index writer in bytes.
    #[arg(long, default_value_t = 1 << 30)]
    heap_bytes: usize,
}

#[derive(Deserialize)]
struct IdOnly {
    work_id: String,
}

#[derive(Deserialize)]
struct Line {
    work_id: String,
    fields: HashMap<String, Vec<Value>>,
}

/// Parse "W<digits>" into the number.
fn parse_work_id(text: &str) -> Result<u64> {
    text.strip_prefix('W')
        .and_then(|digits| digits.parse::<u64>().ok())
        .ok_or_else(|| anyhow!("malformed work id {text:?}"))
}

fn open_lines(path: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    Ok(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(file)).lines())
}

fn list_chunks(docs: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(docs)
        .with_context(|| format!("reading {}", docs.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".jsonl.gz"))
        })
        .collect();
    files.sort();
    Ok(files)
}

fn build_analyzer(name: &str, spec: &Value) -> Result<TextAnalyzer> {
    let tokenizer = spec["tokenizer"]["name"].as_str().unwrap_or_default();
    let filters = spec["filters"].as_array().cloned().unwrap_or_default();
    macro_rules! with_filters {
        ($builder:expr) => {{
            let mut builder = $builder.dynamic();
            for filter in &filters {
                builder = match filter["name"].as_str().unwrap_or_default() {
                    "lowercase" => builder.filter_dynamic(LowerCaser),
                    "remove_long" => {
                        let limit = filter["limit"]
                            .as_u64()
                            .ok_or_else(|| anyhow!("remove_long without limit in {name}"))?;
                        builder.filter_dynamic(RemoveLongFilter::limit(limit as usize))
                    }
                    other => bail!("unsupported filter {other:?} in analyzer {name}"),
                };
            }
            builder.build()
        }};
    }
    Ok(match tokenizer {
        "simple" => with_filters!(TextAnalyzer::builder(SimpleTokenizer::default())),
        "raw" => with_filters!(TextAnalyzer::builder(RawTokenizer::default())),
        "whitespace" => with_filters!(TextAnalyzer::builder(WhitespaceTokenizer::default())),
        other => bail!("unsupported tokenizer {other:?} in analyzer {name}"),
    })
}

/// Kinds of the fields, to convert values without a schema lookup per value.
#[derive(Clone, Copy)]
enum Kind {
    Text,
    Integer,
    Bytes,
}

fn build_schema(description: &Value) -> Result<(Schema, HashMap<String, (Field, Kind)>)> {
    let mut builder = Schema::builder();
    let mut kinds = HashMap::new();
    let fields = description["fields"]
        .as_array()
        .ok_or_else(|| anyhow!("schema.json has no fields list"))?;
    for def in fields {
        let name = def["name"].as_str().ok_or_else(|| anyhow!("field without name"))?;
        let flag = |key: &str| def[key].as_bool().unwrap_or(false);
        let (field, kind) = match def["type"].as_str().unwrap_or_default() {
            "text" => {
                let option = match def["index_option"].as_str().unwrap_or_default() {
                    "position" => IndexRecordOption::WithFreqsAndPositions,
                    "freq" => IndexRecordOption::WithFreqs,
                    "basic" => IndexRecordOption::Basic,
                    other => bail!("unknown index_option {other:?} of field {name}"),
                };
                let tokenizer = def["tokenizer"]
                    .as_str()
                    .ok_or_else(|| anyhow!("text field {name} has no tokenizer"))?;
                // Like tantivy-py 0.26.2: fieldnorms stay at tantivy's default
                // (on) for text fields; fast text fields use the same tokenizer.
                let mut options = TextOptions::default().set_indexing_options(
                    TextFieldIndexing::default()
                        .set_tokenizer(tokenizer)
                        .set_index_option(option),
                );
                if flag("stored") {
                    options = options.set_stored();
                }
                if flag("fast") {
                    options = options.set_fast(Some(tokenizer));
                }
                (builder.add_text_field(name, options), Kind::Text)
            }
            "integer" => {
                let mut options = NumericOptions::default();
                if flag("stored") {
                    options = options.set_stored();
                }
                if flag("indexed") {
                    options = options.set_indexed();
                }
                if flag("fast") {
                    options = options.set_fast();
                }
                (builder.add_i64_field(name, options), Kind::Integer)
            }
            "bytes" => {
                let mut options = BytesOptions::default();
                if flag("stored") {
                    options = options.set_stored();
                }
                if flag("indexed") {
                    options = options.set_indexed();
                }
                if flag("fast") {
                    options = options.set_fast();
                }
                (builder.add_bytes_field(name, options), Kind::Bytes)
            }
            other => bail!("unknown field type {other:?} of field {name}"),
        };
        kinds.insert(name.to_string(), (field, kind));
    }
    Ok((builder.build(), kinds))
}

fn to_document(line: &str, kinds: &HashMap<String, (Field, Kind)>) -> Result<TantivyDocument> {
    let parsed: Line = serde_json::from_str(line)?;
    let mut doc = TantivyDocument::default();
    for (name, values) in &parsed.fields {
        let &(field, kind) = kinds
            .get(name)
            .ok_or_else(|| anyhow!("work {}: unknown field {name:?}", parsed.work_id))?;
        for value in values {
            match (kind, value) {
                (Kind::Text, Value::String(s)) => doc.add_text(field, s),
                (Kind::Integer, Value::Number(n)) => doc.add_i64(
                    field,
                    n.as_i64().ok_or_else(|| anyhow!("non-integer value in {name}"))?,
                ),
                // The record is UTF-8 JSON text and goes in as its bytes.
                (Kind::Bytes, Value::String(s)) => doc.add_bytes(field, s.as_bytes()),
                _ => bail!("work {}: value of wrong type in field {name}", parsed.work_id),
            }
        }
    }
    Ok(doc)
}

/// Add the `count` works of one finished chunk to `added` and print a progress
/// line whenever a new full percent of `total` is reached. The estimate of the
/// time left assumes that the rest goes as fast as the part so far; chunks
/// differ in size, so it is rough.
fn report_progress(
    added: &AtomicUsize,
    reported: &AtomicUsize,
    count: usize,
    total: usize,
    started: Instant,
) {
    let so_far = added.fetch_add(count, Ordering::SeqCst) + count;
    let percent = so_far * 100 / total.max(1);
    // Only the thread that raises the reported percent prints it.
    if reported.fetch_max(percent, Ordering::SeqCst) >= percent {
        return;
    }
    let elapsed = started.elapsed().as_secs_f64() / 60.0;
    let left = elapsed * total.saturating_sub(so_far) as f64 / so_far.max(1) as f64;
    eprintln!(
        "pass 2: {percent}% ({so_far} of {total} works), {elapsed:.0} min so far, \
         about {left:.0} min left"
    );
}

/// Run `job(index)` for every index below `count` on `threads` threads and
/// return the results in index order.
fn parallel_map<T: Send>(
    count: usize,
    threads: usize,
    job: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..count).map(|_| None).collect());
    let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= count || failure.lock().unwrap().is_some() {
                    break;
                }
                match job(i) {
                    Ok(value) => results.lock().unwrap()[i] = Some(value),
                    Err(error) => {
                        failure.lock().unwrap().get_or_insert(error);
                        break;
                    }
                }
            });
        }
    });
    if let Some(error) = failure.into_inner().unwrap() {
        return Err(error);
    }
    Ok(results.into_inner().unwrap().into_iter().map(|v| v.unwrap()).collect())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    let description: Value = serde_json::from_slice(
        &std::fs::read(args.docs.join("schema.json")).context("reading schema.json")?,
    )?;
    let (schema, kinds) = build_schema(&description)?;
    let files = list_chunks(&args.docs)?;
    if files.is_empty() {
        bail!("no *.jsonl.gz chunks in {}", args.docs.display());
    }

    // Pass 1: ids with their position; later positions win.
    let per_file = parallel_map(files.len(), args.threads, |i| {
        let mut ids: Vec<(u64, u32)> = Vec::new();
        for (n, line) in open_lines(&files[i])?.enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let parsed: IdOnly = serde_json::from_str(&line)
                .with_context(|| format!("{} line {}", files[i].display(), n + 1))?;
            ids.push((parse_work_id(&parsed.work_id)?, n as u32));
        }
        Ok(ids)
    })?;
    let mut all: Vec<(u64, u32, u32)> = Vec::with_capacity(per_file.iter().map(Vec::len).sum());
    for (file, ids) in per_file.into_iter().enumerate() {
        all.extend(ids.into_iter().map(|(id, line)| (id, file as u32, line)));
    }
    let read = all.len();
    all.sort_unstable();
    // Within one id the positions are ascending, so all but the last lose.
    let mut skip: Vec<Vec<u32>> = vec![Vec::new(); files.len()];
    let mut duplicates = 0usize;
    for pair in all.windows(2) {
        if pair[0].0 == pair[1].0 {
            skip[pair[0].1 as usize].push(pair[0].2);
            duplicates += 1;
        }
    }
    drop(all);
    for lines in &mut skip {
        lines.sort_unstable();
    }
    eprintln!(
        "pass 1: {read} read, {duplicates} duplicates ({:.1}s)",
        started.elapsed().as_secs_f64()
    );

    // Pass 2: decode in parallel, add to one writer.
    std::fs::create_dir_all(&args.out_dir)?;
    let index = Index::create_in_dir(&args.out_dir, schema)
        .context("creating the index (is there one already?)")?;
    for (name, spec) in description["analyzers"].as_object().into_iter().flatten() {
        index.tokenizers().register(name, build_analyzer(name, spec)?);
    }
    let threads = args.threads.max(1);
    // Progress of pass 2: works added so far, and the last percent reported.
    let total = read - duplicates;
    let added = AtomicUsize::new(0);
    let reported = AtomicUsize::new(0);
    let pass2 = Instant::now();
    // Each merge runs on one thread, so the merge pool gets as many threads as
    // the indexing does; the final merges otherwise leave most cores idle.
    let options = IndexWriterOptions::builder()
        .num_worker_threads(threads)
        .num_merge_threads(threads)
        .memory_budget_per_thread(args.heap_bytes / threads)
        .build();
    let writer: IndexWriter = index.writer_with_options(options)?;
    let indexed = parallel_map(files.len(), threads, |i| {
        let skipped = &skip[i];
        let mut count = 0usize;
        for (n, line) in open_lines(&files[i])?.enumerate() {
            let line = line?;
            if line.trim().is_empty() || skipped.binary_search(&(n as u32)).is_ok() {
                continue;
            }
            let doc = to_document(&line, &kinds)
                .with_context(|| format!("{} line {}", files[i].display(), n + 1))?;
            writer.add_document(doc)?;
            count += 1;
        }
        report_progress(&added, &reported, count, total, pass2);
        Ok(count)
    })?
    .iter()
    .sum::<usize>();
    let mut writer = writer;
    let seconds = pass2.elapsed().as_secs_f64();
    eprintln!("pass 2: all works added ({seconds:.1}s); committing");
    writer.commit()?;
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("commit done ({seconds:.1}s); waiting for the final merges");
    writer.wait_merging_threads()?;
    eprintln!("merges done ({:.1}s)", started.elapsed().as_secs_f64());
    println!("read: {read}");
    println!("duplicates dropped: {duplicates}");
    println!("indexed: {indexed}");
    println!("seconds: {:.1}", started.elapsed().as_secs_f64());
    Ok(())
}
