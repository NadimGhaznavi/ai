---
title: "My AI projects"
lang: en
locale: en-US
language_name: English
translation_key: ai-projects
permalink: /pages/projects/
description: "How a snake learned a bad habit, what I tried next and how a language model helped sort my movies."
---

My first [AI Snake game]({{ '/pages/ai-snake-game/' | relative_url }}#limitations-and-lessons-learned)
learned a neat trick. The snake would follow the edge of the board until
it lined up with the food, cut straight across to eat it, then head back
to the edge. It worked beautifully until the snake got long enough to
run into itself.

I changed the rewards a little. A move towards the food earned a point
and a move away cost a point. That broke the habit. It also gave me a
good reason to keep playing with Snake. I could change one thing and
actually *see* the difference.

## Can one AI coach another?

In [AI Snake Lab](https://snakelab.osoyalce.com/) I could try different
kinds of neural networks and compare their scores. With
[AI Hydra](https://aihydra.osoyalce.com/) I could run the games on one
machine and watch them from another.

I also had a computer in my basement writing haiku about
random numbers. What would happen if I gave that language model the results
of a few hundred games of Snake and asked what it would try next?

That’s the idea behind [Ax3l](https://ax3l.osoyalce.com/).
[Snake Lab](https://snakelabserver.osoyalce.com/) plays the games and
keeps score. The model studies the results and suggests a change to the
way the snake trains. Then we play another round and see how good the
advice was.

[Watch Ax3l Live](https://ax3l.osoyalce.com/live/){: .btn}
[Try Simple Snake yourself](https://simplesnake.osoyalce.com/){: .btn}

## What’s in this folder?

I’d spent years collecting movies and TV shows. I could usually tell which
episode I was looking at from a messy filename, but doing that for every
episode of every season was another matter.

[R3el](https://r3el.osoyalce.com/) uses a language model running on my
own hardware to make sense of the filenames. It looks up the titles in
The Movie Database and builds a catalogue I can browse by poster, title
or cast. [LlamaSrv](https://llamasrv.osoyalce.com/) lets me share that
local model with other applications.

## Building and looking after the software

The snake gets to start over every time it crashes. I have to look after
the software I write for years. I wrote about [what that costs](https://blog.osoyalce.com/journal/managing-ai-productivity/)
and why I use [BMForge](https://bmforge.osoyalce.com/) to pass along the
lessons from one project to the next.

<details markdown="1">
<summary>Source code, packages and earlier experiments</summary>

- [Original Snake code](https://github.com/NadimGhaznavi/ai/tree/main/snake) and [Patrick Loeber’s tutorial](https://www.youtube.com/watch?v=L8ypSXwyBds)
- AI Snake Lab · [GitHub](https://github.com/NadimGhaznavi/ai_snake_lab) · [PyPI](https://pypi.org/project/ai_snake_lab/)
- AI Hydra · [GitHub](https://github.com/NadimGhaznavi/ai_hydra) · [PyPI](https://pypi.org/project/ai-hydra/) · [Documentation](https://ai-hydra.readthedocs.io/en/latest/)
- [Snake Lab Server](https://github.com/NadimGhaznavi/snake-lab) · [Ax3l](https://github.com/NadimGhaznavi/ax3l) · [Ax3l Live source](https://github.com/NadimGhaznavi/snake-web-code) · [Snake Web dashboard](https://snakeweb.osoyalce.com/)
- [R3el](https://github.com/NadimGhaznavi/r3el) · [BMForge](https://github.com/NadimGhaznavi/bmforge)

</details>

---

[AI at Bear & Moose]({{ '/' | relative_url }}) · [My blog](https://blog.osoyalce.com/)
