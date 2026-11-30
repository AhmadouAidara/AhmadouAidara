<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-foot2-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-foot2-light.svg">
  <img src="assets/banner-foot2-light.svg" width="100%" alt="Ahmadou Aidara, École des Ponts and MVA. Generative models and 3D/4D vision. A player runs up to a penalty kick while possible shots are sampled: he slips, dribbles past a defender and shoots over the bar, hits the post, then scores in the top corner.">
</picture>

<!-- Links (CV, LinkedIn, email) go here once provided. -->

### About

I'm an engineering student at École des Ponts, in applied mathematics and computer science, currently in the MVA master's program (Mathematics, Vision, Learning) at ENS Paris-Saclay. I work on generative models for images, 3D/4D reconstruction from video, and LLM agents.

**I'm looking for a research internship from April 2027.**

### Research

- **[Revision-Aware Independent Agent Graphs for Dynamic Reasoning](https://arxiv.org/abs/2610.01249)** (RIAG), submitted to ICLR 2027<br>Yan Luo, Selim-Antoine Lali, Jeremy Moebel, Iliass Khoutaibi, Ahmadou Aidara, Mengyu Wang. When a stream of events keeps revising which documents a task depends on, a bounded multi-agent policy resolves the valid version at each query time, reuses cached solutions and only audits or repairs what changed. 54.2% joint routing-and-answer accuracy at 0.62 model calls per query, against 32.2% at 18 calls for the strongest baseline.
- **[VAGS: Velocity Adaptive Guidance Scale for Image Editing and Generation](https://arxiv.org/abs/2605.15661)**<br>An adaptive guidance scale for image editing and generation, driven by the velocity of the generative flow.

### Projects

- **[Entering the Matrix](https://github.com/AhmadouAidara/rec-vis)**, with Aden Elmi<br>Do the motion cues that VGGT4D reads in VGGT's attention survive in the frozen VGGT-Ω? A training-free port that separates moving objects from the static scene in feed-forward 3D reconstruction, evaluated on DAVIS.
- **[Image classification under distribution shift](https://github.com/AhmadouAidara/recvis-a3-synthetic-cifar)**<br>CIFAR-10 classifiers tested on shifted images, with fine-tuned DFN ViT-H and SigLIP 2 trained on CIFAR-10 and Stable Diffusion images, then Noisy Student self-training. 96.8% accuracy on the private Kaggle leaderboard.
- **[Chess post-training](https://github.com/AhmadouAidara/chess-post-training)**<br>Post-training a 947k-parameter chess language model against an alpha-beta engine, with on-policy distillation from Stockfish (DAgger), RL on game outcomes, and an offline centipawn-loss proxy to see through noisy evaluations.
- **[Crowd simulation](https://github.com/AhmadouAidara/crowd-simulation-train-platform)**, with Aden Elmi<br>Real-time agent-based pedestrian simulation at a train/platform interface.
