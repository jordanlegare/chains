use flate2::{write::GzEncoder, Compression};
use serde_json::Value;
use std::{fs, io::Write, path::Path, process::Command};

fn invoke(dir: &Path, args: &[&str], success: bool) -> String {
    let r = Command::new(env!("CARGO_BIN_EXE_industry"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        r.status.success(),
        success,
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    String::from_utf8(r.stdout).unwrap()
}

fn shard(dir: &Path, name: &str, data: &str) {
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(data.as_bytes()).unwrap();
    fs::write(dir.join("ngrams").join(name), gz.finish().unwrap()).unwrap();
}

fn setup() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    fs::create_dir(d.path().join("ngrams")).unwrap();
    fs::write(
        d.path().join("books.yaml"),
        include_str!("../books.yaml").replace("100000", "2"),
    )
    .unwrap();
    d
}

#[test]
fn weighted_books_and_portable_ensemble() {
    let tmp = setup();
    let d = tmp.path();
    shard(d,"1-a.gz","Book\t1950,10000,10\t2005,60,4\t2018,10,3\nBook_NOUN\t2010,300000,4\nbooks\t2000,5000000000,30\n123\t2000,100000,1\n");
    shard(
        d,
        "1-b.gz",
        "book\t2005,70,2\ncat\t2010,135,34\nsmall\t2010,20,10\n",
    );
    for _ in 0..2 {
        let result: Value =
            serde_json::from_str(&invoke(d, &["words", "create", "books.yaml"], true)).unwrap();
        let model: Value =
            serde_json::from_slice(&fs::read(d.join(result["file"].as_str().unwrap())).unwrap())
                .unwrap();
        assert_eq!(
            model["words"],
            serde_json::json!({"book":140,"books":5000000000u64})
        );
    }
    let predict = ["words", "predict", "bo", "books.yaml"];
    let before = invoke(d, &predict, true);
    assert!(before.contains("\"models\":2"));
    let save = ["words", "save", "backup.chains", "books.yaml"];
    invoke(d, &save, true);
    invoke(d, &save, false);
    fs::remove_dir_all(d.join("ngrams")).unwrap();
    fs::remove_dir_all(d.join("word-models")).unwrap();
    let restore = ["words", "restore", "backup.chains", "books.yaml"];
    invoke(d, &restore, true);
    invoke(d, &restore, true);
    assert_eq!(before, invoke(d, &predict, true));
    fs::write(d.join("word-models/books/words-other.json"), "keep").unwrap();
    invoke(d, &restore, false);
    assert_eq!(
        fs::read_to_string(d.join("word-models/books/words-other.json")).unwrap(),
        "keep"
    );
}

#[test]
fn rejects_corrupt_input_and_incomplete_restore() {
    let tmp = setup();
    let d = tmp.path();
    shard(d, "1-a.gz", "book\t2011,bad,20\n");
    let create = ["words", "create", "books.yaml"];
    invoke(d, &create, false);
    shard(d, "1-a.gz", "book\t2011,1000,20\n");
    let path = d.join("ngrams/1-a.gz");
    let mut bytes = fs::read(&path).unwrap();
    bytes.pop();
    fs::write(path, bytes).unwrap();
    invoke(d, &create, false);
    assert!(!d.join("word-models").exists());
    shard(d, "1-a.gz", "book\t2011,1000,20\n");
    invoke(d, &create, true);
    invoke(d, &create, true);
    invoke(d, &["words", "save", "good.chains", "books.yaml"], true);
    let data = fs::read_to_string(d.join("good.chains")).unwrap();
    fs::remove_dir_all(d.join("word-models")).unwrap();
    for bad in [
        data.lines().take(2).collect::<Vec<_>>().join("\n"),
        data.replacen("words-", "words-../../", 1),
    ] {
        fs::write(d.join("bad.chains"), bad).unwrap();
        invoke(d, &["words", "restore", "bad.chains", "books.yaml"], false);
        assert_eq!(
            fs::read_dir(d.join("word-models/books")).unwrap().count(),
            0
        );
    }
}

#[test]
fn numeric_predictions_survive_restore() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    fs::write(
        d.join("industry.yaml"),
        include_str!("../industry.yaml").replace("600", "5"),
    )
    .unwrap();
    fs::write(d.join("example.csv"), include_bytes!("../example.csv")).unwrap();
    invoke(d, &["create"], true);
    invoke(d, &["create"], true);
    let before = invoke(d, &["run", "--trace"], true);
    invoke(d, &["save", "backup.chains"], true);
    fs::remove_dir_all(d.join("models")).unwrap();
    fs::remove_file(d.join("example.csv")).unwrap();
    invoke(d, &["restore", "backup.chains"], true);
    assert_eq!(before, invoke(d, &["run", "--trace"], true));
}

#[test]
fn gru_learns_prefix_context_and_restores_across_processes() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let yaml = include_str!("../words-gru.yaml")
        .replace("hidden: 32", "hidden: 16")
        .replace("epochs: 60", "epochs: 120")
        .replace("batch_size: 16", "batch_size: 3")
        .replace("length: 128", "length: 12")
        .replace("# seed: 42", "seed: 42");
    fs::write(d.join("words.yaml"), &yaml).unwrap();
    fs::write(
        d.join("words.txt"),
        "axyk axym bxyk bxym axyk axyk axyk bxym bxym bxym é école internationalization",
    )
    .unwrap();
    for _ in 0..2 {
        let result: Value = serde_json::from_str(&invoke(d, &["words", "create"], true)).unwrap();
        assert_eq!(result["vocabulary"], 6);
    }
    let predict = |key: &str| -> Value {
        serde_json::from_str(&invoke(d, &["words", "predict", key], true)).unwrap()
    };
    let before = predict("axy");
    assert_eq!(before["models"], 2);
    assert_eq!(before["suggestions"][0], "axyk");
    assert_eq!(predict("bxy")["suggestions"][0], "bxym");
    assert_eq!(predict("Éc")["suggestions"][0], "école");
    assert_eq!(
        predict("aaaaaaaaaaaaa")["suggestions"],
        serde_json::json!([])
    );
    let novel = predict("aa");
    let generated = novel["suggestions"].as_array().unwrap();
    assert!(!generated.is_empty());
    for suggestion in generated {
        let w = suggestion.as_str().unwrap();
        assert!(w.starts_with("aa") && (3..=12).contains(&w.chars().count()));
    }
    invoke(d, &["words", "save", "gru.chains"], true);
    fs::remove_dir_all(d.join("word-models")).unwrap();
    fs::remove_file(d.join("words.txt")).unwrap();
    invoke(d, &["words", "restore", "gru.chains"], true);
    assert_eq!(predict("axy"), before);
    assert_eq!(predict("aa"), novel);
    fs::write(
        d.join("words.yaml"),
        yaml.replace("allow_unknown_words: true", "allow_unknown_words: false"),
    )
    .unwrap();
    assert_eq!(predict("aa")["suggestions"], serde_json::json!([]));
    assert_eq!(
        predict("axy")["suggestions"],
        serde_json::json!(["axyk", "axym"])
    );
}

#[test]
fn gru_accepts_weighted_books_and_rejects_incompatible_models() {
    let tmp = setup();
    let d = tmp.path();
    shard(
        d,
        "1-a.gz",
        "Thing\t2009,5000000000,12\nThink\t2010,125,12\n",
    );
    let yaml = include_str!("../books-gru.yaml")
        .replace("length: 128", "length: 5")
        .replace("allow_unknown_words: true", "allow_unknown_words: false");
    fs::write(d.join("books.yaml"), &yaml).unwrap();
    invoke(d, &["words", "create", "books.yaml"], true);
    let args = ["words", "predict", "thi", "books.yaml"];
    let output: Value = serde_json::from_str(&invoke(d, &args, true)).unwrap();
    assert_eq!(output["suggestions"].as_array().unwrap().len(), 2);
    fs::write(d.join("books.yaml"), yaml.split("\ngru:").next().unwrap()).unwrap();
    invoke(d, &args, false);
}
