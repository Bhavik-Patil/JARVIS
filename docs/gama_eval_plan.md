# Gama Evaluation Plan

## Objective
Evaluate the integration of Gama in a WSL2 environment compared to the existing Faster-Whisper setup.

## Test Sets
- Hindi-English (Code-mixed)
- Marathi-English (Code-mixed)
- Hindi-Marathi-English (Trilingual)

## Metrics
- WER (Word Error Rate)
- CER (Character Error Rate)
- Model load time
- Transcription latency
- RAM / VRAM usage
- CPU / GPU usage
- Real-time factor (RTF)

## Procedure
1. Establish baseline with existing Faster-Whisper setup.
2. Configure Gama in isolated WSL2 environment.
3. Run test sets against both.
4. Compare metrics based on both publisher-reported and local measurements.
