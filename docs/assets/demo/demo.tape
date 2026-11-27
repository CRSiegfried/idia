# Records docs/assets/demo.gif, the terminal recording at the top of the README.
# From the repository root, after `uv sync`: vhs docs/assets/demo/demo.tape
# It needs vhs, ttyd and ffmpeg on the PATH.

Output docs/assets/demo.gif

Set Shell bash
Set FontSize 20
Set Width 1100
Set Height 720
Set Padding 26
Set TypingSpeed 28ms
Set Theme "Catppuccin Mocha"

Hide
Type "source .venv/bin/activate && cd docs/assets/demo && export PS1='$ ' && clear"
Enter
Sleep 1500ms
Show

Sleep 400ms
Type "python triage.py"
Sleep 500ms
Enter
Sleep 10s

Hide
Type "clear"
Enter
Sleep 300ms
Show
Type "python triage.py --thread"
Sleep 500ms
Enter
Sleep 5s

Hide
Type "rm -rf __pycache__"
Enter
Sleep 300ms
