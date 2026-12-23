"""Local, greedy generation for the agent and the world model."""


CONTEXT_TOKENS = 32768


class LocalModel:
    def __init__(self, path, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, device_map={"": device}, dtype="auto", local_files_only=True
        ).eval()

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(self, instruction, context, limit, *, scores=False):
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": context},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        length = inputs.input_ids.shape[1]
        limit = min(limit, CONTEXT_TOKENS - length)
        if limit <= 0:
            raise ValueError("Context length exceeded")
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=limit,
                output_scores=scores,
                return_dict_in_generate=True,
            )
            tokens = output.sequences[0, length:]
            logprobs = []
            if scores:
                logprobs = self.model.compute_transition_scores(
                    output.sequences, output.scores, normalize_logits=True
                )[0].tolist()
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip(), logprobs
