
//!
//! Agent REPL qui :
//!   1. Reçoit une intention (prompt utilisateur)
//!   2. L'envoie à Ollama (modèle local) pour raisonnement
//!   3. Construit un IR (intermediate representation)
//!   4. Le strategist choisit la cible (Rust/Python/Dart/TSX)
//!   5. Le polyglot_emitter génère le code
//!   6. Le sandbox valide (syntaxe + dry-run si possible)
//!   7. Affiche le résultat

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::io::{self, Write};
use std::time::Duration;

mod ollama;

use ingestion::Ingester;
use ir::Intent;
use polyglot_emitter::{Emitter, LlmBackend};
use strategist::Strategist;

#[derive(Parser, Debug)]
#[command(
    name = "le-codeur-de-demain",
    version = "0.2.0",
    about = "Agent de compilation d'intentions vers du code polyglotte — parle à Ollama",
    long_about = "Pipeline: ingestion -> IR -> strategist -> polyglot_emitter -> sandbox"
)]
struct Cli {
    /// Hôte Ollama (défaut: http://localhost:11434)
    #[arg(long, env = "OLLAMA_HOST_URL", default_value = "http://localhost:11434")]
    ollama_url: String,

    /// Modèle Ollama à utiliser
    #[arg(short = 'm', long, env = "OLLAMA_MODEL", default_value = "codeurdedemain")]
    model: String,

    /// Température du LLM
    #[arg(short = 't', long, default_value_t = 0.3)]
    temperature: f32,

    /// Contexte max (tokens)
    #[arg(long, default_value_t = 8192)]
    num_ctx: u32,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Mode interactif REPL (défaut)
    Chat {
        /// Prompt système additionnel
        #[arg(long)]
        system: Option<String>,
    },
    /// Pipeline one-shot: intention -> code
    Compile {
        /// Intention en langage naturel
        #[arg(short, long)]
        intent: String,
        /// Langage cible forcé (rust|python|dart|tsx)
        #[arg(short, long)]
        lang: Option<String>,
        /// Fixture à charger (news_feed|figma_webhook|figma_nodes|chemin)
        #[arg(short, long)]
        fixture: Option<String>,
    },
    /// Liste les modèles Ollama disponibles
    Models,
    /// Vérifie la connexion à Ollama
    Doctor,
    /// Affiche l'IR d'une intention sans générer de code
    Explain {
        #[arg(short, long)]
        intent: String,
    },
    /// Compile un export Figma (JSON) en composant UI (TSX ou Dart)
    Figma {
        /// Chemin vers le fichier JSON Figma (ou nom d'une fixture: figma_nodes)
        #[arg(short, long)]
        input: String,
        /// Cible: tsx ou dart (défaut: tsx)
        #[arg(short, long, default_value = "tsx")]
        target: String,
    },
}

// ---------------------------------------------------------------------------
// Adapter: polyglot_emitter::LlmBackend -> ollama::Client
// ---------------------------------------------------------------------------
struct OllamaBackend(ollama::Client);

impl LlmBackend for OllamaBackend {
    fn generate(&self, system: &str, prompt: &str) -> anyhow::Result<String> {
        self.0.generate(prompt, Some(system))
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let cli = Cli::parse();

    let ollama = ollama::Client::new(&cli.ollama_url, &cli.model, cli.temperature, cli.num_ctx)
        .with_timeout(Duration::from_secs(300));

    match cli.command.unwrap_or(Commands::Chat { system: None }) {
        Commands::Chat { system } => run_repl(&ollama, system.as_deref()),
        Commands::Compile { intent, lang, fixture } => {
            run_compile(&ollama, &intent, lang.as_deref(), fixture.as_deref())
        }
        Commands::Models => run_models(&ollama),
        Commands::Doctor => run_doctor(&ollama),
        Commands::Explain { intent } => run_explain(&ollama, &intent),
        Commands::Figma { input, target } => run_figma(&input, &target),
    }
}

// ---------------------------------------------------------------------------
// Figma compile (hors LLM, déterministe)
// ---------------------------------------------------------------------------
fn run_figma(input: &str, target: &str) -> Result<()> {
    let json = if std::path::Path::new(input).exists() {
        std::fs::read_to_string(input)?
    } else {
        // Essayer comme nom de fixture
        let fx = format!("fixtures/{}.json", input);
        if std::path::Path::new(&fx).exists() {
            std::fs::read_to_string(fx)?
        } else {
            anyhow::bail!("Fichier introuvable: {} (ni comme chemin ni comme fixture)", input);
        }
    };
    let tgt = match target.to_lowercase().as_str() {
        "dart" => figma_compiler::UiTarget::Dart,
        _ => figma_compiler::UiTarget::Tsx,
    };
    let comp = figma_compiler::compile(&json, tgt)?;
    println!("Composant: {} ({})", comp.name, comp.lang);
    println!("\n```{}\n{}\n```", comp.lang, comp.code);
    Ok(())
}

// ---------------------------------------------------------------------------
// REPL chat
// ---------------------------------------------------------------------------
fn run_repl(ollama: &ollama::Client, system: Option<&str>) -> Result<()> {
    print_banner();

    match ollama.ping() {
        Ok(v) => log::info!("Ollama: {}", v),
        Err(e) => {
            eprintln!("[!] Ollama ne répond pas sur {}: {}", ollama.base_url(), e);
            eprintln!("[!] Lance: ollama serve  (ou: sudo systemctl start ollama)");
            eprintln!("[!] Vérifie que le modèle existe: ollama list");
            eprintln!("[!] Tu peux quand même taper 'compile <intention>' pour le pipeline local.");
        }
    }

    let sys = system.unwrap_or(
        "Tu es le-codeur-de-demain, un agent de compilation d'intentions vers du code polyglotte \
         (Rust, Python, Dart, TSX/React). Réponds en français, avec du code concret et exécutable."
    );

    let mut history: Vec<ollama::Message> = vec![ollama::Message::system(sys)];
    let mut rl = rustyline::DefaultEditor::new()?;

    println!("Tape 'help' pour les commandes, 'quit' pour sortir.\n");

    loop {
        let line = rl.readline("\x1b[0;32mtoi> \x1b[0m")?;
        let input = line.trim();
        if input.is_empty() { continue; }
        let _ = rl.add_history_entry(input);

        match input {
            "quit" | "exit" | ":q" => {
                println!("Au revoir.");
                return Ok(());
            }
            "help" | "?" => { print_help(); continue; }
            "reset" => {
                history.truncate(1);
                println!("[i] Historique réinitialisé.");
                continue;
            }
            "models" => { if let Err(e) = run_models(ollama) { eprintln!("[ERR] {e}"); } continue; }
            "doctor" => { if let Err(e) = run_doctor(ollama) { eprintln!("[ERR] {e}"); } continue; }
            _ if input.starts_with("compile ") => {
                let intent = &input[8..];
                if let Err(e) = run_compile(ollama, intent, None, None) {
                    eprintln!("[ERR] {e:#}");
                }
                continue;
            }
            _ if input.starts_with("explain ") => {
                let intent = &input[8..];
                if let Err(e) = run_explain(ollama, intent) {
                    eprintln!("[ERR] {e:#}");
                }
                continue;
            }
            _ => {}
        }

        // Conversation normale avec le LLM
        history.push(ollama::Message::user(input));
        print!("\x1b[0;35magent> \x1b[0m");
        io::stdout().flush().ok();
        match ollama.chat_stream(&history) {
            Ok(reply) => {
                println!("{}", reply);
                history.push(ollama::Message::assistant(&reply));
                if history.len() > 20 {
                    let sys_msg = history[0].clone();
                    let recent: Vec<_> = history.into_iter().skip(2).collect();
                    history = vec![sys_msg];
                    history.extend(recent);
                }
            }
            Err(e) => {
                eprintln!("\n[ERR] Chat échoué: {e}");
                eprintln!("[i] Vérifie que 'ollama serve' tourne et que le modèle '{}' existe.", ollama.model());
                history.pop();
            }
        }
        println!();
    }
}

// ---------------------------------------------------------------------------
// Pipeline compile
// ---------------------------------------------------------------------------
fn run_compile(
    ollama: &ollama::Client,
    intent: &str,
    lang: Option<&str>,
    fixture: Option<&str>,
) -> Result<()> {
    println!("[1/5] Ingestion de l'intention...");
    let ingester = Ingester::new();
    let raw = if let Some(fx) = fixture {
        ingester.ingest_with_fixture(intent, fx)?
    } else {
        ingester.ingest(intent)?
    };
    println!("      -> source: {}, contexte: {} octets", raw.source, raw.context.len());

    println!("[2/5] Construction de l'IR...");
    let mut ir = Intent::from_raw(&raw);
    if let Some(l) = lang {
        ir = ir.with_target_lang(l.parse().unwrap_or(ir::TargetLang::Rust));
    }
    println!("      -> target: {}, fixtures: {}", ir.target_lang, ir.fixtures.len());

    println!("[3/5] Stratégie...");
    let strat = Strategist::new();
    let plan = strat.plan(&ir)?;
    println!("      -> étapes: {}", plan.steps.len());
    for (i, s) in plan.steps.iter().enumerate() {
        println!("         {}. {}", i + 1, s);
    }

    println!("[4/5] Génération du code via Ollama...");
    let backend = OllamaBackend(ollama.clone());
    let emitter = Emitter::new(backend);
    let artifact = emitter.emit(&ir, &plan)?;
    println!("      -> langage: {}", artifact.lang);
    println!("      -> taille: {} octets, {} lignes", artifact.code.len(), artifact.code.lines().count());

    println!("[5/5] Validation sandbox...");
    let sb = sandbox::Sandbox::new();
    let report = sb.validate(&sandbox::CodeInput {
        lang: artifact.lang.clone(),
        code: artifact.code.clone(),
    })?;
    if report.ok {
        println!("      -> OK: syntaxe valide, prêt à exécuter");
        if let Some(warn) = &report.warning {
            println!("      -> warning: {}", warn);
        }
    } else {
        println!("      -> KO: {}", report.error.as_deref().unwrap_or("?"));
    }

    println!("\n======== CODE GÉNÉRÉ ========");
    println!("```{}", artifact.lang);
    println!("{}", artifact.code);
    println!("```");
    if !artifact.explanation.is_empty() {
        println!("\n--- Explication ---");
        println!("{}", artifact.explanation);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Explain (IR only, no LLM call)
// ---------------------------------------------------------------------------
fn run_explain(ollama: &ollama::Client, intent: &str) -> Result<()> {
    let _ = ollama;
    let ing = Ingester::new();
    let raw = ing.ingest(intent)?;
    let ir = Intent::from_raw(&raw);
    println!("Intent: {}", intent);
    println!("Source: {}", raw.source);
    println!("Target: {}", ir.target_lang);
    println!("Fixtures: {:?}", ir.fixtures);
    println!("Tags: {:?}", ir.tags);
    if !raw.context.is_empty() {
        println!("Context:\n{}", raw.context);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------
fn run_models(ollama: &ollama::Client) -> Result<()> {
    println!("Modèles Ollama disponibles:");
    let models = ollama.list_models()?;
    if models.is_empty() {
        println!("  (aucun modèle. Lance: ollama pull llama3.2)");
    } else {
        for m in models {
            println!("  - {}  ({} Mo)", m.name, m.size / 1_048_576);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Doctor
// ---------------------------------------------------------------------------
fn run_doctor(ollama: &ollama::Client) -> Result<()> {
    println!("Doctor:");
    match ollama.ping() {
        Ok(v) => println!("  [OK] Ollama en ligne: {}", v),
        Err(e) => {
            println!("  [KO] Ollama injoignable: {}", e);
            return Ok(());
        }
    }
    let models = ollama.list_models()?;
    let names: Vec<_> = models.iter().map(|m| m.name.as_str()).collect();
    if names.contains(&ollama.model()) {
        println!("  [OK] Modèle '{}' disponible", ollama.model());
    } else {
        println!("  [!] Modèle '{}' absent. Dispo: {:?}", ollama.model(), names);
        println!("      Crée-le: ./scripts/install_codeurdedemain_ollama.sh");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------
fn print_banner() {
    println!("\x1b[0;35m");
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║          le-codeur-de-demain  v0.2.0                     ║");
    println!("║   pipeline: ingestion → IR → strategist → emitter → sbx  ║");
    println!("║   backend : Ollama (modèle local)                        ║");
    println!("╚══════════════════════════════════════════════════════════╝");
    println!("\x1b[0m");
}

fn print_help() {
    println!("Commandes REPL:");
    println!("  <texte>          pose une question au LLM (conversation multi-tour)");
    println!("  compile <texte>  pipeline complet: génère du code à partir d'une intention");
    println!("  explain <texte>  affiche l'IR d'une intention (sans appeler le LLM)");
    println!("  models           liste les modèles Ollama disponibles");
    println!("  doctor           vérifie la connexion Ollama et le modèle");
    println!("  reset            vide l'historique de conversation");
    println!("  help             cette aide");
    println!("  quit / exit      quitter")
