use industry::words::assist::Engine;
fn main() -> anyhow::Result<()> {
    let engine = Engine::open("words-gru.yaml")?;
    println!("{:?}", engine.predict("open the ter"));
    Ok(())
}
