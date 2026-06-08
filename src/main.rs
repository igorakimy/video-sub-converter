use anyhow::{Result, bail};
use silero_vad_rust::silero_vad::model::{LoadOptions, load_silero_vad_with_options};
use silero_vad_rust::silero_vad::utils_vad::{SpeechTimestamp, VadParameters};
use silero_vad_rust::{get_speech_timestamps, read_audio};
use std::env;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;
use whisper_rs::{install_logging_hooks, DtwParameters, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const SAMPLE_RATE: usize = 16_000;
const VAD_THRESHOLD: f32 = 0.5;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();

    if args.len() != 3 {
        bail!("Usage: cargo run --release -- <model.bin> <audio.wav>");
    }

    let model_path = &args[1];
    let audio_path = &args[2];

    let audio = Arc::new(read_audio(audio_path, SAMPLE_RATE as u32)?);

    println!(
        "Loaded audio: {:.2} minutes",
        audio.len() as f32 / SAMPLE_RATE as f32 / 60.0
    );

    let options = LoadOptions {
        opset_version: 15,
        force_onnx_cpu: false,
        ..Default::default()
    };

    let mut vad_model = load_silero_vad_with_options(options)?;

    let vad_params = VadParameters {
        return_seconds: false,
        threshold: VAD_THRESHOLD,
        sampling_rate: SAMPLE_RATE as u32,
        ..Default::default()
    };

    println!("Running VAD...");

    let speech_regions = get_speech_timestamps(&audio, &mut vad_model, &vad_params)?;

    println!("Detected {} speech regions", speech_regions.len());

    let chunk_ranges = create_chunk_ranges(&speech_regions);

    println!("Created {} chunks", chunk_ranges.len());

    let ctx = WhisperContext::new_with_params(
        model_path,
        WhisperContextParameters {
            use_gpu: true,
            flash_attn: true,
            gpu_device: 0,
            dtw_parameters: DtwParameters::default(),
        },
    )?;

    let results: Vec<String> = chunk_ranges
        .iter()
        .map(|&(start, end)| {
            let chunk = &audio[start..end];
            transcribe_chunk(&ctx, chunk).unwrap_or_default()
        })
        .collect();

    let mut final_lines = Vec::new();
    for line in results {
        let cleaned = clean_text(&line);
        if cleaned.is_empty() {
            continue;
        }
        final_lines.push(cleaned);
    }

    let mut file = File::create("result.txt")?;

    for line in final_lines {
        writeln!(file, "{}", line)?;
    }

    println!("Done.");

    Ok(())
}

fn create_chunk_ranges(regions: &[SpeechTimestamp]) -> Vec<(usize, usize)> {
    regions
        .iter()
        .map(|r| (r.start as usize, r.end as usize))
        .collect()
}

fn transcribe_chunk(ctx: &WhisperContext, audio: &[f32]) -> Result<String> {
    let mut state = ctx.create_state()?;

    let mut params = FullParams::new(SamplingStrategy::BeamSearch {
        beam_size: 5,
        patience: 1.0,
    });

    install_logging_hooks();
    params.set_language(Some("ru"));
    params.set_n_threads(2);
    params.set_translate(false);
    params.set_no_context(false);
    params.set_print_progress(false);
    params.set_print_special(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    state.full(params, audio)?;

    let n = state.full_n_segments();

    let mut text = String::new();

    for i in 0..n {
        let segment = state.get_segment(i).unwrap();
        text.push_str(segment.to_string().trim());
        text.push(' ');
    }

    Ok(text)
}

fn clean_text(text: &str) -> String {
    text.replace('\n', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}
