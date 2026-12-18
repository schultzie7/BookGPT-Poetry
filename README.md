BookGPT: A Poetry Language Model Built From Scratch

A small GPT-style transformer trained from scratch (no pretrained weights) on 80 public-domain poetry books from Project Gutenberg, with a chat loop at the end. Built as a Virginia Tech coursework project to understand every stage of the LLM pipeline: data collection, cleaning, tokenization, architecture, training, evaluation, and generation.

Expectations: A 14M-parameter model trained for a few minutes learns to write like its books (rhythm, archaic diction, rhyme-shaped endings). It does not learn facts or reasoning and cannot actually answer questions.

Results at a Glance
Metric	Value
Corpus	80 poetry books, ~16M characters, ~2.9M words
Tokenizer	Byte-level BPE, 8,192 vocab, 3.41 chars/token
Model	6 layers, 6 heads, 384-dim, 256-token context
Parameters	13,891,584 (weights tied)
Best validation loss	4.57 (perplexity 97) at step 2,750
Memorization check	0% of generated 8-grams found in training data
Pipeline

1. Responsible scraping

Pulls from an official Project Gutenberg mirror instead of gutenberg.org, following its robot-access policy
2-second delay between requests, a descriptive User-Agent, and local caching so each book downloads once

2. Cleaning

Strips Gutenberg headers, licenses, credits, markup, and footnotes; normalizes quotes
Verse-aware unwrapping: the first cleaner flattened every poem into a single line. The v2 cleaner detects verse blocks (70%+ of lines start with a capital, mean line length <= 62 chars) and preserves line and stanza breaks, keeping 288,937 verse line breaks
Held out 8 whole books for validation so the score reflects writing ability, not memorization

3. Tokenizer

Trained a custom byte-level BPE tokenizer on the training books only
Compared 1,024 / 8,192 / 32,000 vocab sizes on context coverage, embedding share of the model, and tokens seen per vocab entry. Chose 8,192 as the best balance for this model and corpus size

4. Model and training

GPT-2-style decoder written out in PyTorch: token + position embeddings, causal self-attention, pre-norm residual blocks, tied output weights
Verified the untrained loss is about ln(8192) = 9.01 as a sanity check
Trained 3,000 steps (batch 64) on a Colab T4 GPU, with a smaller CPU fallback config

5. Experiments (1,500 steps each)

Run	Best val loss	Gap (val - train)	ms/step	Params
Baseline	4.730	0.656	150	13.9M
2 layers	4.790	0.646	73	6.8M
No dropout	4.685	0.789	147	13.9M
Shallower model was slightly worse but ran about 2x faster per step, and depth did not drive the train/validation gap
Removing dropout helped at this training length, since the model is still underfitting. It would likely hurt with longer training
Mild overfitting appears late: validation loss turned up after step 2,750 while training loss kept falling

6. Generation and chat

Compared four sampling settings (greedy, cautious, default, wild) on fluency, variety, and coherence
Greedy decoding loops on a single line, the default (temp 0.8, top-k 50) gave the best balance, and high temperature broke into non-words
Chat loop continues a scene as dialogue. The model only sees the last 256 tokens, so it forgets context after a few turns
Sample Output

Default sampling (temperature 0.8, top-k 50), prompted with the first line:

The moon came up above the silent sea,
All night in the night's warm grey;
The sun in the night I saw
The light o' the dimples light.
Repository Contents
.
├── Schultz_bookgpt.ipynb        # Full pipeline: scrape, clean, tokenize, train, evaluate, chat
├── Schultz_bookgpt_report.pdf   # Written report with analysis for each stage
└── README.md
How to Run
Open Schultz_bookgpt.ipynb in Google Colab
Select Runtime > Change runtime type > T4 GPU
Run all cells. Book downloads take about 4 to 6 minutes (the 2-second delay is intentional; please don't lower it or download in parallel)

Key settings at the top of the notebook:

python
SUBJECT = "Poetry"     # Gutenberg subject filter
N_CANDIDATES = 100     # books to download
N_BOOKS = 80           # books kept after cleaning
SEED = 1337            # makes the train/validation split reproducible

Change SUBJECT or AUTHOR to train on a different corpus.

Tech Stack

Python, PyTorch, Hugging Face tokenizers, pandas, NumPy, matplotlib, Google Colab

Limitations and Next Steps
14M parameters and about 4M training tokens is enough for style, not knowledge
A 256-token context window limits multi-turn coherence
Turning this into an assistant would need far more scale, much longer context, and instruction tuning on conversational data
Acknowledgments

Text from Project Gutenberg (public domain), downloaded via an official mirror.

