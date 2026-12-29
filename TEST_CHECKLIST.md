# RyuMetal test checklist

Run after a big change, before tagging a known-good build. Items marked
"eye" can only be judged by watching real content; counters alone do not
pass them.

- [ ] Anime/SDR file plays with VT Smooth on, no visible flicker or
      stutter, Stats verdict reads plainly. (eye)
- [ ] 4K HDR file plays with EDR/HDR picture as expected, no dropped
      frames in a normal scene. (eye)
- [ ] Seek, pause and resume: audio stays in sync, picture settles
      within about a second, no freeze.
- [ ] Subtitles show (embedded track and same-name .srt/.ass sidecar),
      and the delay control still works.
- [ ] Red button hides the window and pauses; Dock click restores and
      resumes at the same spot; Cmd-Q quits.
- [ ] Log button appends a fresh snapshot to
      `~/Desktop/apps/debug-files/ryumetal-log.txt`.
