"""Milestones in the history of AI that aren't single papers (the papers live in learnjax/papers.py).

Each event: year (int, the year it happened or began), title, who, what, why_it_mattered,
module (the course module slug that teaches or rebuilds it, or None), url (a source to read more).
Dates are kept to the year when months are uncertain; ranges are noted in `what`.
"""

W = "https://en.wikipedia.org/wiki/"

EVENTS = [
    # ---------------------------------------------------------------- Foundations
    {"year": 1943, "title": "The McCulloch–Pitts neuron", "who": "Warren McCulloch, Walter Pitts",
         "what": "A neuron modeled as a threshold logic unit: weighted inputs, fire if the sum passes a threshold.",
         "why_it_mattered": "The first mathematical model connecting brains and computation.",
         "module": "29-perceptron-hopfield", "url": W + "Artificial_neuron"},
    {"year": 1950, "title": "Turing's imitation game", "who": "Alan Turing",
         "what": "'Computing Machinery and Intelligence' asks whether machines can think and proposes a test.",
         "why_it_mattered": "Framed the question the field has argued about ever since.",
         "module": None, "url": W + "Turing_test"},
    {"year": 1956, "title": "The Dartmouth workshop names the field", "who": "John McCarthy, Marvin Minsky, "
         "Claude Shannon, Nathaniel Rochester", "what": "A summer workshop proposed in 1955 coins 'artificial "
         "intelligence' and gathers the field's founders.",
         "why_it_mattered": "AI becomes a research discipline with a name and a community.",
         "module": None, "url": W + "Dartmouth_workshop"},
    {"year": 1958, "title": "Rosenblatt's perceptron and the Mark I", "who": "Frank Rosenblatt",
         "what": "A learning rule that adjusts weights from mistakes, built in hardware as the Mark I Perceptron.",
         "why_it_mattered": "The first machine that learned to classify patterns from examples.",
         "module": "29-perceptron-hopfield", "url": W + "Perceptron"},
    {"year": 1966, "title": "ELIZA", "who": "Joseph Weizenbaum",
         "what": "A pattern-matching chatbot imitating a psychotherapist; users read understanding into it.",
         "why_it_mattered": "The first chatbot, and the first lesson in how easily people anthropomorphize text.",
         "module": None, "url": W + "ELIZA"},
    {"year": 1969, "title": "Minsky & Papert's 'Perceptrons'", "who": "Marvin Minsky, Seymour Papert",
         "what": "A book proving single-layer perceptrons can't compute functions like XOR.",
         "why_it_mattered": "Helped turn funding and attention away from neural networks for over a decade.",
         "module": "29-perceptron-hopfield", "url": W + "Perceptrons_(book)"},
    # ---------------------------------------------------------------- Winters & expert systems
    {"year": 1973, "title": "The Lighthill report", "who": "James Lighthill (UK Science Research Council)",
         "what": "A critical review of AI research in Britain, which led to deep funding cuts.",
         "why_it_mattered": "A trigger of the first 'AI winter' (roughly 1974–1980).",
         "module": None, "url": W + "Lighthill_report"},
    {"year": 1974, "title": "The first AI winter", "who": "Funding agencies in the US and UK",
         "what": "Roughly 1974–1980: promises outran results, and money for AI research dried up.",
         "why_it_mattered": "Taught the field a lasting lesson about hype.",
         "module": None, "url": W + "AI_winter"},
    {"year": 1980, "title": "The expert-systems boom", "who": "Edward Feigenbaum and others; companies like DEC",
         "what": "Through the 1980s, rule-based 'expert systems' (e.g. XCON at DEC) encode specialists' "
              "knowledge as if-then rules.",
         "why_it_mattered": "Symbolic AI's commercial peak — and its brittleness showed why learning from data matters.",
         "module": None, "url": W + "Expert_system"},
    {"year": 1982, "title": "Hopfield networks", "who": "John Hopfield",
         "what": "A recurrent network that stores memories as low points of an energy function.",
         "why_it_mattered": "Brought physicists into neural networks; cited by the 2024 Nobel Prize in Physics.",
         "module": "29-perceptron-hopfield", "url": W + "Hopfield_network"},
    {"year": 1984, "title": "Cyc begins", "who": "Douglas Lenat",
         "what": "A decades-long project to hand-encode common-sense knowledge as logical assertions.",
         "why_it_mattered": "The most ambitious bet on symbolic AI.",
         "module": None, "url": W + "Cyc"},
    {"year": 1986, "title": "Backpropagation popularized", "who": "David Rumelhart, Geoffrey Hinton, Ronald Williams",
         "what": "A Nature paper shows backpropagation training multi-layer networks to learn useful internal "
              "representations.", "why_it_mattered": "Answered Minsky & Papert: hidden layers can be trained.",
         "module": "03-autodiff", "url": W + "Backpropagation"},
    {"year": 1987, "title": "The second AI winter", "who": "The AI industry",
         "what": "From the late 1980s into the early 1990s, the Lisp-machine market collapsed and expert "
              "systems proved costly to maintain.",
         "why_it_mattered": "Symbolic AI's decline set the stage for statistical methods.",
         "module": None, "url": W + "Lisp_machine"},
    {"year": 1989, "title": "Catastrophic interference", "who": "Michael McCloskey and Neal Cohen",
         "what": "A network taught simple arithmetic facts one set after another lost the first set almost entirely "
              "while learning the second.",
         "why_it_mattered": "Named the central problem of continual learning; neural networks still have it.",
         "module": "49-continual-learning", "url": "https://doi.org/10.1016/S0079-7421(08)60536-8"},
    {"year": 1989, "title": "LeNet: convolutional networks read digits", "who": "Yann LeCun and colleagues at Bell Labs",
         "what": "1989–1998: convolutional networks trained by backprop recognize handwritten digits, later "
              "reading many US bank checks.", "why_it_mattered": "The blueprint for every CNN that followed.",
         "module": "12-cnns", "url": W + "LeNet"},
    # ---------------------------------------------------------------- Statistical ML & the revival
    {"year": 1997, "title": "Deep Blue beats Kasparov", "who": "IBM (Feng-hsiung Hsu, Murray Campbell and others)",
         "what": "A chess computer using massive search and hand-tuned evaluation wins a match against the world "
              "champion.", "why_it_mattered": "A landmark for AI — but by search, not learning.",
         "module": "34-deep-rl-alphazero", "url": W + "Deep_Blue_versus_Garry_Kasparov"},
    {"year": 1997, "title": "Long short-term memory", "who": "Sepp Hochreiter, Jürgen Schmidhuber",
         "what": "A recurrent cell with gates that lets gradients flow across long sequences.",
         "why_it_mattered": "Made recurrent networks practical; dominated sequence modeling until Transformers.",
         "module": "31-rnn-seq2seq", "url": W + "Long_short-term_memory"},
    {"year": 2006, "title": "Deep belief nets revive 'deep learning'", "who": "Geoffrey Hinton, Simon Osindero, Yee-Whye Teh",
         "what": "Layer-by-layer pre-training makes deep networks trainable, rebranding the field as deep learning.",
         "why_it_mattered": "Restarted serious interest in deep neural networks.",
         "module": None, "url": W + "Deep_belief_network"},
    {"year": 2007, "title": "CUDA makes GPUs programmable", "who": "NVIDIA",
         "what": "A C-like platform for general-purpose computing on GPUs.",
         "why_it_mattered": "Cheap parallel compute became the engine of the deep-learning boom.",
         "module": "23-kernels", "url": W + "CUDA"},
    {"year": 2007, "title": "Multi-dimensional recurrent networks", "who": "Alex Graves, Santiago Fernández, Jürgen Schmidhuber",
         "what": "A recurrent cell swept across an image from all four corners, so every pixel sees the whole picture.",
         "why_it_mattered": "Won handwriting competitions in 2009; faded because each sweep is sequential on a GPU, then returned in 2024 as vision state-space models' cross-scan.",
         "module": "31b-mdrnn", "url": "https://arxiv.org/abs/0705.2011"},
    {"year": 2009, "title": "The ImageNet dataset", "who": "Fei-Fei Li and colleagues",
         "what": "Millions of labeled images, with an annual competition from 2010.",
         "why_it_mattered": "Gave deep learning the data and the benchmark to prove itself.",
         "module": "12-cnns", "url": W + "ImageNet"},
    # ---------------------------------------------------------------- Deep learning
    {"year": 2012, "title": "AlexNet wins ImageNet", "who": "Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton",
         "what": "A GPU-trained CNN cuts the ImageNet error rate far below every other entry.",
         "why_it_mattered": "The moment the field switched to deep learning.",
         "module": "12-cnns", "url": W + "AlexNet"},
    {"year": 2013, "title": "word2vec", "who": "Tomas Mikolov and colleagues at Google",
         "what": "Fast word embeddings where vector arithmetic captures meaning (king − man + woman ≈ queen).",
         "why_it_mattered": "Made 'meaning as a vector' mainstream.",
         "module": "30-word2vec", "url": W + "Word2vec"},
    {"year": 2013, "title": "DQN learns Atari from pixels", "who": "DeepMind (Volodymyr Mnih and colleagues)",
         "what": "2013–2015: a deep Q-network learns dozens of Atari games from the screen and the score alone.",
         "why_it_mattered": "Deep reinforcement learning is born.",
         "module": "34-deep-rl-alphazero", "url": W + "Deep_reinforcement_learning"},
    {"year": 2013, "title": "Adversarial examples", "who": "Christian Szegedy and colleagues; Ian Goodfellow, "
         "Jonathon Shlens, Christian Szegedy (2014)",
         "what": "Changes too small to see, found by following the gradient with respect to the pixels, make an "
              "image classifier confidently wrong.",
         "why_it_mattered": "Showed that high accuracy is not robustness, and started adversarial machine learning.",
         "module": "53-style-transfer", "url": "https://arxiv.org/abs/1312.6199"},
    {"year": 2014, "title": "Generative adversarial networks", "who": "Ian Goodfellow and colleagues",
         "what": "A generator and a discriminator trained against each other produce realistic images.",
         "why_it_mattered": "Started the modern era of generative models.",
         "module": "33-generative-images", "url": W + "Generative_adversarial_network"},
    {"year": 2014, "title": "seq2seq and attention", "who": "Ilya Sutskever, Oriol Vinyals, Quoc Le; "
         "Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio",
         "what": "Encoder-decoder RNNs translate sentences; attention lets the decoder look back at every input word.",
         "why_it_mattered": "Attention, the core of the Transformer, starts here.",
         "module": "31-rnn-seq2seq", "url": W + "Seq2seq"},
    {"year": 2015, "title": "TensorFlow released", "who": "Google Brain",
         "what": "An open-source library for building and training networks as dataflow graphs.",
         "why_it_mattered": "Deep learning tools reach everyone; its compiler work led to XLA.",
         "module": None, "url": W + "TensorFlow"},
    {"year": 2015, "title": "ResNet", "who": "Kaiming He and colleagues at Microsoft Research",
         "what": "Residual connections let networks go over 100 layers deep; wins ImageNet 2015.",
         "why_it_mattered": "Residual connections are in every modern architecture, Transformers included.",
         "module": "11-training-craft", "url": W + "Residual_neural_network"},
    {"year": 2015, "title": "DeepDream and neural style transfer", "who": "Alexander Mordvintsev, Chris Olah, Mike "
         "Tyka (Google); Leon Gatys, Alexander Ecker, Matthias Bethge",
         "what": "Optimising an image through a frozen network: DeepDream amplified whatever a layer saw; style "
              "transfer repainted a photo with a painting's textures, matched as Gram matrices of VGG features.",
         "why_it_mattered": "Neural-network art reached the public, and the idea of a loss computed by a pretrained "
                            "network (a perceptual loss) spread across image generation.",
         "module": "53-style-transfer", "url": "https://arxiv.org/abs/1508.06576"},
    {"year": 2016, "title": "AlphaGo beats Lee Sedol", "who": "DeepMind",
         "what": "Neural networks plus tree search win 4–1 against one of the world's best Go players.",
         "why_it_mattered": "Go was thought to be a decade away from falling to machines.",
         "module": "34-deep-rl-alphazero", "url": W + "AlphaGo_versus_Lee_Sedol"},
    {"year": 2016, "title": "Google's TPUs revealed", "who": "Google",
         "what": "Custom matrix-multiply chips built for neural-network workloads.",
         "why_it_mattered": "Hardware designed for deep learning — and JAX's home platform.",
         "module": "24-parallelism", "url": W + "Tensor_Processing_Unit"},
    {"year": 2016, "title": "ROCm and HIP launch", "who": "AMD",
         "what": "An open-source GPU compute stack, with HIP as a CUDA-like programming interface.",
         "why_it_mattered": "The stack running this course on your RX 7600 XT.",
         "module": "00-environment", "url": W + "ROCm"},
    {"year": 2016, "title": "PyTorch released", "who": "Facebook AI Research",
         "what": "A Python-first, eager-execution deep-learning library.",
         "why_it_mattered": "Became the most widely used research framework.",
         "module": "10-mlp", "url": W + "PyTorch"},
    # ---------------------------------------------------------------- Transformers & scale
    {"year": 2017, "title": "The Transformer", "who": "Ashish Vaswani and colleagues at Google",
         "what": "'Attention Is All You Need' drops recurrence entirely; attention alone, trained in parallel.",
         "why_it_mattered": "The architecture behind nearly every large model since.",
         "module": "15-attention", "url": W + "Transformer_(deep_learning_architecture)"},
    {"year": 2017, "title": "XLA, the compiler under JAX", "who": "Google",
         "what": "An optimizing compiler for linear algebra that fuses operations and targets CPUs, GPUs and TPUs.",
         "why_it_mattered": "Every jax.jit call in this course goes through it.",
         "module": "06-jit-xla", "url": "https://openxla.org/xla"},
    {"year": 2017, "title": "AlphaZero", "who": "DeepMind",
         "what": "One self-play algorithm masters chess, shogi and Go with no human games.",
         "why_it_mattered": "Showed search plus learning generalizes across games.",
         "module": "34-deep-rl-alphazero", "url": W + "AlphaZero"},
    {"year": 2018, "title": "JAX released", "who": "Google (Roy Frostig, Matthew Johnson, Chris Leary and others)",
         "what": "Autograd's NumPy-style differentiation combined with XLA compilation, via composable transforms.",
         "why_it_mattered": "The framework this whole course is built on.",
         "module": "06-jit-xla", "url": "https://github.com/jax-ml/jax"},
    {"year": 2018, "title": "BERT and GPT", "who": "Google (BERT); OpenAI (GPT)",
         "what": "Pre-train a Transformer on lots of text, then adapt it: BERT as an encoder, GPT as a decoder.",
         "why_it_mattered": "Pre-training became the standard recipe for language.",
         "module": "32-bert-vs-gpt", "url": W + "BERT_(language_model)"},
    {"year": 2018, "title": "Turing Award for deep learning", "who": "Yoshua Bengio, Geoffrey Hinton, Yann LeCun",
         "what": "Computing's top prize (announced in 2019) goes to the three researchers who kept neural networks "
              "alive.", "why_it_mattered": "Official recognition that deep learning had won.",
         "module": None, "url": W + "Turing_Award"},
    {"year": 2019, "title": "GPT-2's staged release", "who": "OpenAI",
         "what": "A 1.5B-parameter language model released in stages over worries about misuse.",
         "why_it_mattered": "The start of public debate about releasing powerful models.",
         "module": "16-gpt", "url": W + "GPT-2"},
    {"year": 2020, "title": "GPT-3 and scaling laws", "who": "OpenAI",
         "what": "A 175B-parameter model that learns tasks from examples in the prompt; loss follows smooth power "
              "laws in size, data and compute.", "why_it_mattered": "Scale itself became the strategy.",
         "module": "16-gpt", "url": W + "GPT-3"},
    {"year": 2020, "title": "AlphaFold 2 at CASP14", "who": "DeepMind (John Jumper, Demis Hassabis and colleagues)",
         "what": "Predicts protein structures with accuracy close to experiments.",
         "why_it_mattered": "Deep learning solving a 50-year-old science problem.",
         "module": None, "url": W + "AlphaFold"},
    {"year": 2021, "title": "CLIP and DALL·E", "who": "OpenAI",
         "what": "CLIP learns a shared space for images and text; DALL·E generates images from text.",
         "why_it_mattered": "Text became the interface to images.",
         "module": "33-generative-images", "url": W + "DALL-E"},
    {"year": 2022, "title": "Stable Diffusion", "who": "Stability AI, LMU Munich (CompVis), Runway",
         "what": "An open latent-diffusion model that generates images on consumer GPUs.",
         "why_it_mattered": "Open weights put image generation on anyone's computer.",
         "module": "33-generative-images", "url": W + "Stable_Diffusion"},
    # ---------------------------------------------------------------- The LLM era
    {"year": 2022, "title": "ChatGPT", "who": "OpenAI",
         "what": "A GPT model tuned with human feedback, released as a free chat app in November.",
         "why_it_mattered": "AI reached the public almost overnight.",
         "module": "35-rlhf-dpo", "url": W + "ChatGPT"},
    {"year": 2022, "title": "Editing and merging weights directly", "who": "MIT & Northeastern (ROME); "
         "University of Washington & others (task arithmetic)",
         "what": "ROME found where GPT stores a fact and rewrote it with a rank-one change to one MLP matrix; task "
              "arithmetic added and subtracted fine-tunes' weight changes to combine or remove skills.",
         "why_it_mattered": "Weights became something you could edit on purpose without retraining; model merging "
                            "(TIES, DARE, mergekit) followed.",
         "module": "46-weights-by-hand", "url": "https://arxiv.org/abs/2202.05262"},
    {"year": 2023, "title": "Llama and the open-weights wave", "who": "Meta AI, then many others",
         "what": "Strong model weights released for researchers, then openly; local tools like llama.cpp follow.",
         "why_it_mattered": "Made running and fine-tuning LLMs on your own hardware normal.",
         "module": "19-local-serving", "url": W + "Llama_(language_model)"},
    {"year": 2023, "title": "Mamba", "who": "Albert Gu, Tri Dao",
         "what": "A selective state-space model that processes long sequences in linear time.",
         "why_it_mattered": "The first serious challenger to attention in years.",
         "module": "36-mamba-ssm", "url": W + "Mamba_(deep_learning_architecture)"},
    {"year": 2023, "title": "Uncensored models", "who": "Eric Hartford, and many fine-tuners after him",
         "what": "Filter the refusals out of an instruction dataset (WizardLM's 70,000 ChatGPT answers lost 21%) and "
              "fine-tune a base model on what is left.",
         "why_it_mattered": "Made the case that alignment could be a layer added on top of an open model, not "
                            "built into it, and started the trade in uncensored open weights.",
         "module": "50-uncensored-models", "url": "https://erichartford.com/uncensored-models"},
    {"year": 2024, "title": "Refusal is one direction", "who": "Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, "
         "Nanda",
         "what": "In 13 open chat models, refusal runs through a single residual-stream direction; projecting it out "
              "of the weights removes refusal in minutes, with no training (soon called abliteration).",
         "why_it_mattered": "Showed how thin a chat model's safety training can be once its weights are public.",
         "module": "50-uncensored-models", "url": "https://arxiv.org/abs/2406.11717"},
    {"year": 2024, "title": "Sparse autoencoders read a production model", "who": "Anthropic (Scaling "
         "Monosemanticity); OpenAI; Google DeepMind (Gemma Scope)",
         "what": "Sparse autoencoders trained on a large model's activations found millions of readable features "
              "(the Golden Gate Bridge, code bugs, deception) and could steer the model by turning one up.",
         "why_it_mattered": "Interpretability moved from toy models to frontier ones; reading and steering "
                            "activations became everyday tools.",
         "module": "47-reading-activations",
         "url": "https://transformer-circuits.pub/2024/scaling-monosemanticity/"},
    {"year": 2024, "title": "Nobel Prizes for AI", "who": "Physics: John Hopfield, Geoffrey Hinton; Chemistry: "
         "David Baker, Demis Hassabis, John Jumper",
         "what": "Physics for foundational work on neural networks; Chemistry for protein design and structure prediction.",
         "why_it_mattered": "Science's highest honors went to AI work for the first time.",
         "module": "29-perceptron-hopfield", "url": "https://www.nobelprize.org/prizes/physics/2024/summary/"},
    {"year": 2025, "title": "DeepSeek-R1 and reinforcement learning for reasoning", "who": "DeepSeek",
         "what": "An open model trained with reinforcement learning on verifiable rewards to reason step by step.",
         "why_it_mattered": "Showed RL with checkable answers can teach models to reason, and released it openly.",
         "module": "26-reasoning", "url": W + "DeepSeek"},
    {"year": 2024, "title": "Small models from big ones: distillation and pruning", "who": "Google (Gemma 2); "
         "NVIDIA (Minitron); Meta (Llama 3.2)",
         "what": "Small open models trained on a bigger model's predictions instead of only the next token, or cut "
              "down from a bigger model and healed by distillation.",
         "why_it_mattered": "Made 1–9B models far better than their size and training budget suggested; most "
                            "small open models since are distilled.",
         "module": "42-small-models", "url": "https://arxiv.org/abs/2407.14679"},
    {"year": 2025, "title": "Linear-attention hybrids go to production", "who": "Alibaba (Qwen3-Next); Moonshot AI "
         "(Kimi Linear); NVIDIA (Nemotron-H)",
         "what": "Large models whose layers are mostly Gated DeltaNet or Mamba-2, with attention in a few (one in "
              "four in Qwen3-Next and Kimi Linear): a fixed-size memory in most layers, a KV cache in the rest.",
         "why_it_mattered": "Cut long-context memory and decoding cost severalfold, and revived the 1992 idea of "
                            "fast weights; MiniMax-M2 went the other way, back to full attention.",
         "module": "41-linear-attention-hybrids", "url": "https://arxiv.org/abs/2510.26692"},
    {"year": 2020, "title": "Vision transformers", "who": "Dosovitskiy et al. (Google Brain)",
         "what": "A plain Transformer on an image cut into 16 × 16 patches matched the best CNNs once pretrained on "
              "enough data.",
         "why_it_mattered": "One architecture for text and images; ViT encoders became the eyes of CLIP, SigLIP "
                            "and every open vision-language model.",
         "module": "43-vision-language", "url": "https://arxiv.org/abs/2010.11929"},
    {"year": 2023, "title": "Language models learn to see: LLaVA", "who": "Liu, Li, Wu, Lee (Wisconsin, Microsoft)",
         "what": "A frozen CLIP image encoder, a small projector into an open LLM, and GPT-4-written visual "
              "instruction data.",
         "why_it_mattered": "A recipe any lab could afford; most open vision-language models since (SmolVLM, "
                            "PaliGemma, Qwen-VL) follow its shape.",
         "module": "43-vision-language", "url": "https://arxiv.org/abs/2304.08485"},
    {"year": 2025, "title": "Learned sparse attention", "who": "DeepSeek (NSA, DSA); Moonshot AI (MoBA)",
         "what": "Attention where each query reads a few blocks or tokens it selects itself, trained sparse; "
              "DeepSeek V3.2 reads 2,048 tokens per query, chosen by a small indexer.",
         "why_it_mattered": "Long contexts got cheaper without giving up attention: DeepSeek halved its API prices "
                            "on V3.2's launch.",
         "module": "44-sparse-attention", "url": "https://arxiv.org/abs/2502.11089"},
    {"year": 2025, "title": "Diffusion language models scale up", "who": "Renmin University & Ant Group (LLaDA); "
         "Inception (Mercury); Google DeepMind (Gemini Diffusion)",
         "what": "Language models that start from a passage of blanks and fill in many tokens per step, in any "
              "order, trained by masked diffusion; LLaDA reached 8B parameters.",
         "why_it_mattered": "The first serious alternative to left-to-right generation; sold on speed (over "
                            "1,000 tokens/s reported), at some cost in quality per parameter.",
         "module": "45-diffusion-lm", "url": "https://arxiv.org/abs/2502.09992"},
    {"year": 2025, "title": "Attribution graphs trace a model's reasoning", "who": "Anthropic (Ameisen, Lindsey "
         "et al.); open-sourced as circuit-tracer with Decode Research and Neuronpedia",
         "what": "Replace every MLP by a sparse transcoder, freeze attention, and the path from a prompt to an answer "
              "becomes a graph of readable features, with error nodes marking what isn't explained.",
         "why_it_mattered": "Showed multi-step reasoning and planning inside Claude 3.5 Haiku, and made circuit "
                            "tracing a tool anyone can run on open models.",
         "module": "48-tracing-circuits",
         "url": "https://transformer-circuits.pub/2025/attribution-graphs/methods.html"},
    {"year": 2026, "title": "Language models that sleep", "who": "Google Research (Behrouz, Hashemi, Javanmard, "
         "Mirrokni); MIT (Shenfeld, Damani, Agrawal) and ETH Zurich (Hübotter)",
         "what": "A model with new information in its prompt teaches itself to answer without it (self-distillation), "
              "into newly added low-rank experts, then practises on data it writes itself.",
         "why_it_mattered": "Turned the 1995 complementary-learning-systems idea (fast memory, slow memory, replay in "
                            "sleep) into a training recipe for language models.",
         "module": "49-continual-learning", "url": "https://arxiv.org/abs/2606.03979"},
    {"year": 2026, "title": "New axes of sparsity: LatentMoE and Engram", "who": "NVIDIA; DeepSeek",
         "what": "Experts that work in a compressed latent width (shipped in Nemotron 3), and hashed n-gram lookup "
              "tables beside the experts.",
         "why_it_mattered": "Once FLOPs were sparse, the limits became bytes moved and knowledge rebuilt by "
                            "computation; both papers attack those.",
         "module": "40-latentmoe-engram", "url": "https://arxiv.org/abs/2601.07372"},
    # ---------------------------------------------------------------- symbolic ↔ statistical bridge
    {"year": 2023, "title": "Vector-symbolic architectures solve Raven's matrices", "who": "IBM Research Zurich",
         "what": "A system combining neural perception with hyperdimensional (vector-symbolic) reasoning solves "
              "abstract-reasoning puzzles.", "why_it_mattered": "One modern bridge between symbolic and statistical AI.",
         "module": None, "url": W + "Hyperdimensional_computing"},
    {"year": 2026, "title": "Weight-space programming", "who": "MIT CSAIL (Takehi, Teoh, Zhang, Khattab)",
         "what": "An LLM given another network's raw weights and a few forward passes edits them by reasoning, with "
              "no gradients: removing a looping direction lifted a 0.8B model's MATH-500 score from 7.9% to 48.1%.",
         "why_it_mattered": "LLMs doing the hand-editing of Module 46; follow-ups had models edit their own weights.",
         "module": "46-weights-by-hand", "url": "https://rikiyat.github.io/blog/weight-space-programming/"},
    {"year": 2023, "title": "I-JEPA: predicting in embedding space", "who": "Assran, LeCun and colleagues (Meta AI)",
         "what": "Learn image features by predicting the embeddings of hidden blocks from a visible block, not their "
              "pixels, against a slowly updated copy of the encoder; no hand-designed augmentations.",
         "why_it_mattered": "The first large result for LeCun's 2022 proposal to build world models that predict "
                            "abstractions rather than every detail.",
         "module": "52-jepa", "url": "https://arxiv.org/abs/2301.08243"},
    {"year": 2025, "title": "JEPA reaches video, robots and language", "who": "Meta AI (V-JEPA 2); Huang, LeCun, "
         "Balestriero (LLM-JEPA)",
         "what": "V-JEPA 2 learned from over a million hours of video and, with under 62 hours of robot video, planned "
              "pick-and-place moves zero-shot; LLM-JEPA added an embedding-prediction term to language-model "
              "fine-tuning.",
         "why_it_mattered": "Embedding prediction became a working alternative to generating every pixel or token, "
                            "including for deciding what to do.",
         "module": "52-jepa", "url": "https://arxiv.org/abs/2506.09985"},
    {"year": 2023, "title": "llama.cpp and GGUF", "who": "Georgi Gerganov and contributors (ggml-org)",
         "what": "LLaMA inference in plain C/C++ on a laptop CPU, days after the weights leaked; in August 2023 the GGUF "
              "format put each model's architecture name and hyperparameters next to its weights.",
         "why_it_mattered": "Running models locally became a matter of downloading one file; new architectures arrive "
                            "as pull requests that teach llama.cpp their graph.",
         "module": "54-llamacpp-arch", "url": "https://github.com/ggml-org/llama.cpp"},
    {"year": 2023, "title": "Unsloth: faster fine-tuning on one GPU", "who": "Daniel and Michael Han",
         "what": "Hand-written Triton kernels for RoPE, RMSNorm, cross-entropy and the LoRA backward pass, plus "
              "checkpointing that offloads to RAM; later, quantized models with per-tensor precision.",
         "why_it_mattered": "QLoRA fine-tuning of 7–9B models on consumer GPUs became routine.",
         "module": "57-unsloth", "url": "https://github.com/unslothai/unsloth"},
    {"year": 2025, "title": "Running MoE models bigger than the GPU", "who": "llama.cpp users and maintainers",
         "what": "Keeping attention and shared weights on the GPU and only the routed experts in system RAM "
              "(-ot exps=CPU, then --n-cpu-moe) ran DeepSeek, Qwen3 and gpt-oss on gaming cards.",
         "why_it_mattered": "Mixture-of-experts models became the ones people run at home, and models began shipping "
                            "parts designed for the split.",
         "module": "56-llamacpp-qwen4", "url": "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md"},
    {"year": 2023, "title": "Function calling and structured outputs", "who": "OpenAI, then every local server",
         "what": "Chat models that answer with a tool name and JSON arguments (June 2023), then JSON mode and "
              "schema-constrained outputs; llama.cpp, LM Studio and others answered the same API.",
         "why_it_mattered": "Scripts and agents could rely on a model's output shape, and one client works with "
                            "any server.",
         "module": "59-workflows", "url": "https://platform.openai.com/docs/guides/function-calling"},
    {"year": 2025, "title": "Heretic: abliteration on autopilot", "who": "Philipp Emanuel Weidmann",
         "what": "A tool that removes refusals from any chat model by searching over abliteration settings "
              "(direction, per-layer strength, norm preservation, later learned low-rank edits) to minimize refusals "
              "and divergence from the original at once.",
         "why_it_mattered": "Uncensoring a model went from a research recipe to one command, and showed how thin "
                            "a refusal can be.",
         "module": "58-heretic", "url": "https://github.com/p-e-w/heretic"},
    {"year": 2026, "title": "Qwen4", "who": "Alibaba (Qwen team)",
         "what": "A 35B-parameter mixture of experts with 3B active per token combining Gated DeltaNet, block-sparse "
              "attention, an Engram table, a multi-token-prediction head and four residual streams "
              "(hyper-connections), small enough to run on a desktop.",
         "why_it_mattered": "Most of the frontier's 2024–2026 architecture ideas, in one open model.",
         "module": "55-qwen4-anatomy", "url": "https://huggingface.co/blog/qwen4"},
    {"year": 2018, "title": "Universal Transformers", "who": "Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser (Google)",
         "what": "A transformer that applies one block over and over, with a learned per-position decision of when to "
              "stop, instead of a stack of different layers.",
         "why_it_mattered": "Depth became a loop that can run longer on harder inputs: the idea behind every "
                            "looped and recurrent-depth model since.",
         "module": "61-looped-models", "url": "https://arxiv.org/abs/1807.03819"},
    {"year": 2025, "title": "Recurrent depth at scale", "who": "Geiping et al. (Huginn); Zhu et al. (Ouro)",
         "what": "Language models pretrained with a looped core block (Huginn, 3.5B, February) and looped models "
              "with a learned exit (Ouro, October), spending more compute per token by looping more at test time.",
         "why_it_mattered": "Showed looping works at language-model scale, and set off retrofits of existing models.",
         "module": "61-looped-models", "url": "https://arxiv.org/abs/2502.05171"},
    {"year": 2026, "title": "Looped Qwen4", "who": "Jason Titus; SargeDev; Shokou1 (community)",
         "what": "Qwen4-35B-A3B with some middle layers run two or three times per token, with small trained "
              "adapters or none, published within days of each other in December, with benchmark claims that "
              "independent reruns did not reproduce.",
         "why_it_mattered": "A test case in reading benchmark claims: small suites, single runs, and a control "
                            "that moved as much as the effect.",
         "module": "61-looped-models", "url": "https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/"},
]
