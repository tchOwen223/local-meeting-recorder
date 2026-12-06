#!/bin/zsh
# Makes a short two-voice "call" with macOS text-to-speech and runs meetrec on it, no microphone needed.
#   zsh examples/make_demo.sh
# Output: sessions/<date>_demo-call/ with others.wav, transcript.md and transcript.jsonl.
set -e
cd "${0:A:h}/.."
mkdir -p examples/out
say -v Samantha -o examples/out/a1.aiff "Hi everyone, I'm Alex. Let's go through the launch checklist."
say -v Daniel   -o examples/out/b1.aiff "Thanks Alex. I'm Sam. The landing page is ready, but the sign up form still needs testing on phones."
say -v Samantha -o examples/out/a2.aiff "Okay. Sam, can you test the form on an iPhone and an Android phone by Friday?"
say -v Daniel   -o examples/out/b2.aiff "Yes, I'll do that by Friday, and I'll send the results to the group."
for f in a1 b1 a2 b2; do ffmpeg -loglevel error -y -i examples/out/$f.aiff -ar 16000 -ac 1 examples/out/$f.wav; done
ffmpeg -loglevel error -y -f lavfi -t 0.8 -i anullsrc=r=16000:cl=mono examples/out/gap.wav
ffmpeg -loglevel error -y -i examples/out/a1.wav -i examples/out/gap.wav -i examples/out/b1.wav -i examples/out/gap.wav \
  -i examples/out/a2.wav -i examples/out/gap.wav -i examples/out/b2.wav -i examples/out/gap.wav \
  -filter_complex "concat=n=8:v=0:a=1" examples/out/demo_call.wav
.venv/bin/python meetrec.py sim --profile team-example --title "Demo call" --sim-others examples/out/demo_call.wav \
  --room --no-summary --no-browser --speed 2
