from inf_llm_v2 import InfLLMConfig, load_and_patch, InfLLMGenerator

config = InfLLMConfig(n_init=128, n_local=4096, topk=16)

model, tokenizer = load_and_patch(
    "models/Mistral-7B-Instruct-v0.2",
    config,
    verbose=True,
)

gen = InfLLMGenerator(model, tokenizer, config)

prompt = "Tell me a long story about a robot who discovers music."
print(f"Prompt: {prompt}\n")
print("Response:")
print(gen.generate(prompt, max_new_tokens=256))
