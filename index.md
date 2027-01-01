---
title: "From playing Snake to building software"
layout: single
lang: en
locale: en-US
language_name: English
translation_key: ai-home
permalink: /
---

I was telling one of my daughters about an experiment I had running. One AI
was learning to play Snake and a second AI was trying to coach it. By the
end of the conversation, I’d promised her a version she could play around
with herself.

That’s how [Simple Snake](https://simplesnake.osoyalce.com/) came about.
You can play a few games, hand the controls to a neural network and see how
long it takes to beat your best score.

There’s another AI involved in [that story](https://blog.osoyalce.com/journal/simple-snake-project/).
It helped me write the game.

## How I work with AI at Bear & Moose

I use Codex as a programming partner. I tell it what I want someone to be
able to do. We work through the design together, and Codex writes code and
runs tests. I review the results and decide what goes into the project.

Early on, I spent a lot of time repeating myself. Take something as ordinary
as connecting to a database. I’d already worked out how I wanted to do that.
Why was I explaining it all over again every time I started a new project?

That’s why I built **BMForge**. I package the decisions I want to reuse as
skills for Codex. Each skill explains how I do something, gives an example
and spells out how to check the result. The skills live alongside the code.

You’re looking at one of them at work. I asked Codex to give this site the
Bear & Moose look. The project already had a skill that explained which
theme to use and how to check that old links still work.

I’m the architect in this diagram. When I switch from working on
[BMDynIP](https://bmdynip.osoyalce.com/) to [MyCount](https://mycount.osoyalce.com/)
or [DevLog](https://devlog.osoyalce.com/), each project has its own Codex
agent, skills and GitHub repository. The agent can ask BMOps to deploy a
new version. I decide when it goes live.

[![One architect directs three project agents. Each uses its own copy of BMForge skills. BMOps handles requests through Kerberos, uses FreeIPA for credentials and deploys approved containers to K3s.]({{ '/pages/images/project-skills.en.svg' | relative_url }}){: width="1536"}]({{ '/pages/images/project-skills.en.svg' | relative_url }})

[Explore BMForge](https://bmforge.osoyalce.com/){: .btn}
[Why I built it](https://blog.osoyalce.com/journal/bm-forge-project/){: .btn}

I also built a small tool called Next Rel to pick a fresh codename each
time I cut a release. [Explore the project model]({{ '/pages/project-model/' | relative_url }})
to see how it can give me a name even when Codex is offline.

## What happened to the snake?

The coach became [Ax3l](https://ax3l.osoyalce.com/). I also put a language
model to work on a rather different problem. After years of collecting
movies and TV shows, I needed [R3el](https://r3el.osoyalce.com/) to help
me find something to watch.

[Take a tour of my AI projects]({{ '/pages/projects/' | relative_url }}){: .btn}

My early notes are still here, too. I wrote about
[teaching Snake to play]({{ '/pages/ai-snake-game/' | relative_url }}),
[Flappy Bird]({{ '/pages/flappy-bird/' | relative_url }}) and
[experimenting with Atari games]({{ '/pages/ale/' | relative_url }}).
I’ve also kept Richard Sutton’s essay
[The Bitter Lesson]({{ '/pages/bitter-lesson/' | relative_url }}).
