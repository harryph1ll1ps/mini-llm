# mini-llm

## About this project

A small GPT-style language model built from scratch in PyTorch, to learn how LLMs work. This was my work from following Andrej Karpathy's video. At some point I aim to extend the project and refactor.

**What it does**

1. Downloads 5,000 TinyStories from Hugging Face into `corpus.txt` (`download-data.py`).
2. Tokenises the text at character level: one token per unique character.
3. Splits it 90/10 into train and test sets and serves random batches of next-token sequences.
4. Embeds tokens and adds learned positional embeddings.
5. Runs them through 4 transformer blocks: multi-head causal self-attention, a ReLU feed-forward network, residual connections and LayerNorm.
6. Projects to a score for every character in the vocabulary (the LM head).
7. Trains with cross-entropy loss and AdamW, logging train and test loss.
8. Generates 500 characters one at a time by sampling from the predicted distribution.

**What it doesn't do**

- No subword tokenizer (BPE); characters only.
- No post-training: no fine-tuning, alignment or RLHF, so it is a base model that only continues text.
- No KV cache, and no temperature, top-k or top-p sampling.
- No modern components such as RoPE, RMSNorm, SwiGLU or mixture-of-experts.
- No checkpoint saving, so it retrains every run.
- Not built for scale: about 5,000 stories, sized to run on a laptop CPU.

## LLM learnings

<table>
  <tr>
    <th align="center">1. Introduction: The core objective of an LLM</th>
    <th align="center">2. Training data: collection &amp; cleaning</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/2e151061-c85e-4ef4-adeb-0f0ceba6857c" alt="1. Introduction: The core objective of an LLM" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/6b269aa7-111a-4f20-b887-c013b8caeb52" alt="2. Training data: collection and cleaning" width="400" /></td>
  </tr>
  <tr>
    <th align="center">3. Tokenisation</th>
    <th align="center">4. Training sequences &amp; batching</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/32f1341f-2f21-4506-90ff-7df55daffbab" alt="3. Tokenisation" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/7b6237c5-d4c7-4079-ba23-4ec13d1a5e8a" alt="4. Training sequences and batching" width="400" /></td>
  </tr>
  <tr>
    <th align="center">5. Token embeddings &amp; positional information</th>
    <th align="center">6. Self-attention &amp; multi-head attention</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/2b31b82d-78cc-4f54-af85-464c2fff72bd" alt="5. Token embeddings and positional information" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/27e4351a-9d9a-4a2b-aa10-ec0d93b8426e" alt="6. Self-attention and multi-head attention" width="400" /></td>
  </tr>
  <tr>
    <th align="center">7. Context-aware vectors/activations and neural networks</th>
    <th align="center">8. Feed-forward networks</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/b4eeb441-51bc-4992-bf9f-2effabb8b6cb" alt="7. Context-aware vectors/activations and neural networks" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/20e6dfc0-b563-4b0d-90cf-b5dda6478c0e" alt="8. Feed-forward networks" width="400" /></td>
  </tr>
  <tr>
    <th align="center">9. Complete transformer architecture</th>
    <th align="center">10. The output layer</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/b88de986-b744-4739-820b-5848deb0c1a2" alt="9. Complete transformer architecture" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/0fc8920b-e374-4f5c-8be8-7131c7f53dc8" alt="10. The output layer" width="400" /></td>
  </tr>
  <tr>
    <th align="center">11. Pre-training &amp; backpropagation</th>
    <th align="center">12. Post-training, alignment &amp; reasoning</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/2ead0e5b-0bd4-4d3a-8c57-466bb33394d7" alt="11. Pre-training and backpropagation" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/034560f1-761d-4975-b95d-921a0d184cbe" alt="12. Post-training, alignment and reasoning" width="400" /></td>
  </tr>
  <tr>
    <th align="center">13. Inference &amp; autoregressive generation</th>
    <th align="center">14. From LLM to Claude / ChatGPT</th>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/42372d61-33be-4e26-8233-1e26ec2cc862" alt="13. Inference and autoregressive generation" width="400" /></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/6993f12b-8f0f-4d14-8b97-9e57963ca0f6" alt="14. From LLM to Claude / ChatGPT" width="400" /></td>
  </tr>
</table>
