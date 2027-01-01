"""LLM wrapper for disease diagnosis generation.

Supports:
  - GitHub Models API: GPT-4o, Llama, Mistral, etc. (via GITHUB_TOKEN)
  - OpenAI API: GPT-4 (via OPENAI_API_KEY)
  - LM Studio: Local LLM via OpenAI-compatible API at localhost:1234
  - Local HuggingFace: Mistral-7B-Instruct, MMed-Llama3-8B
"""

import re
import os
import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import torch


# GitHub Models: model name → API model ID
GITHUB_MODELS = {
    "gpt-4o": "gpt-4o",
    "gpt-4o-mini": "gpt-4o-mini",
    "llama-3.1-8b": "Meta-Llama-3.1-8B-Instruct",
    "llama-3.1-70b": "Meta-Llama-3.1-70B-Instruct",
    "mistral-large": "Mistral-large-2411",
    "mistral-small": "Mistral-small-2503",
}


class LLMDiagnosisGenerator:
    """Wraps an LLM for concept-based disease diagnosis."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        model_id: Optional[str] = None,
        device: str = "cpu",
        max_new_tokens: int = 20,
    ):
        """
        Args:
            model_name: Model name.
                GitHub Models: 'gpt-4o', 'gpt-4o-mini', 'llama-3.1-8b', etc.
                LM Studio: 'lmstudio' (localhost:1234).
                Local HF: 'mistral', 'mmed_llama3'.
                OpenAI: 'gpt4'.
            model_id: HuggingFace model ID override (local models only).
            device: Torch device string (local models only).
            max_new_tokens: Maximum tokens to generate.
        """
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tokenizer = None

        # Determine backend
        if model_name in GITHUB_MODELS:
            self.backend = "github"
            self.model_id = GITHUB_MODELS[model_name]
        elif model_name == "lmstudio":
            self.backend = "lmstudio"
            # No default: R1 silently used whichever model the old default named,
            # so the backbone must now be stated explicitly on every run.
            if not model_id:
                raise ValueError(
                    "LM Studio backend requires --llm-model-id "
                    "(e.g. 'mmed-llama-3-8b-enins'); see `curl localhost:1234/v1/models`."
                )
            self.model_id = model_id
        elif model_name == "gpt4":
            self.backend = "openai"
            self.model_id = "gpt-4"
        else:
            self.backend = "local"
            local_ids = {
                "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
                "mmed_llama3": "Henrychur/MMed-Llama-3-8B-EnIns",
            }
            self.model_id = model_id or local_ids.get(model_name, model_name)
            self._load_local_model()

    def _load_local_model(self):
        """Load a local HuggingFace model."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16,
            device_map=self.device if self.device != "cpu" else "auto",
            trust_remote_code=True,
        )
        self.model.eval()

    # -----------------------------------------------------------------
    # Generation methods
    # -----------------------------------------------------------------

    def _get_openai_client(self):
        """Create the appropriate OpenAI client for the current backend."""
        import openai

        if self.backend == "github":
            token = os.environ.get("GITHUB_TOKEN")
            if not token:
                raise ValueError(
                    "GITHUB_TOKEN not set. "
                    "Get one at https://github.com/settings/tokens"
                )
            return openai.OpenAI(
                base_url="https://models.inference.ai.azure.com",
                api_key=token,
            )
        elif self.backend == "lmstudio":
            return openai.OpenAI(
                base_url="http://localhost:1234/v1",
                api_key="lm-studio",
            )
        else:  # openai
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set.")
            return openai.OpenAI(api_key=api_key)

    @torch.no_grad()
    def generate(self, prompt: str) -> str:
        """Generate a response from a flat prompt string.

        For local HF models: direct tokenize + generate.
        For API backends: wraps prompt in a single user message.
        """
        if self.backend == "local":
            return self._generate_local(prompt)
        # API backends: wrap in a user message
        messages = [{"role": "user", "content": prompt}]
        return self._generate_chat(messages)

    @torch.no_grad()
    def generate_from_messages(self, messages: List[Dict[str, str]]) -> str:
        """Generate from structured chat messages [{role, content}, ...].

        Uses system/user role separation for chat-tuned APIs.
        Falls back to flat concatenation for local HF models.
        """
        if self.backend == "local":
            flat = "\n\n".join(m["content"] for m in messages)
            return self._generate_local(flat)
        return self._generate_chat(messages)

    def _generate_local(self, prompt: str) -> str:
        """Generate using a local HuggingFace model."""
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def _generate_chat(self, messages: List[Dict[str, str]]) -> str:
        """Generate using any OpenAI-compatible chat API."""
        import warnings
        # Suppress SSL warnings for LM Studio
        warnings.filterwarnings("ignore", message=".*SSL.*")
        warnings.filterwarnings("ignore", message=".*ssl.*")
        
        # Use direct requests for LM Studio to avoid httpx issues
        if self.backend == "lmstudio":
            return self._generate_chat_lmstudio(messages)
        
        client = self._get_openai_client()
        model_id = self.model_id if self.backend != "openai" else "gpt-4"

        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=0,
        )

        # Handle LM Studio error responses (choices=None)
        if response.choices is None:
            error_msg = getattr(response, "error", "Unknown error")
            raise RuntimeError(
                f"LLM API returned no choices. Backend: {self.backend}, "
                f"Model: {model_id}, Error: {error_msg}"
            )

        content = response.choices[0].message.content
        return content.strip() if content else ""
    
    def _generate_chat_lmstudio(self, messages: List[Dict[str, str]]) -> str:
        """Generate using direct HTTP requests for LM Studio."""
        import requests
        import json

        url = "http://localhost:1234/v1/chat/completions"
        data = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": self.max_new_tokens,
            "temperature": 0,
        }

        try:
            response = requests.post(url, json=data, timeout=300)
            response.raise_for_status()
            result = response.json()

            if "choices" not in result or not result["choices"]:
                raise RuntimeError(f"LM Studio returned no choices: {result}")

            content = result["choices"][0]["message"].get("content", "")
            # For thinking models (qwen3.5, etc.): if content is empty,
            # extract answer from reasoning_content
            if not content.strip():
                reasoning = result["choices"][0]["message"].get("reasoning_content", "")
                if reasoning:
                    # Look for final decision in reasoning
                    answer_match = re.search(
                        r'(?:final\s+(?:answer|decision|response))[:\s]*([AB])\b',
                        reasoning, re.IGNORECASE
                    )
                    if answer_match:
                        return answer_match.group(1)
                    # Fallback: last standalone A or B in reasoning
                    last_letter = re.findall(r'\b([AB])\b', reasoning.upper())
                    if last_letter:
                        return last_letter[-1]
            return content.strip() if content else ""
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"LM Studio connection error: {e}")

    # JSON schema whose only field is restricted to the option letters. LM Studio
    # compiles it to a decoding grammar, so the model can only emit A or B.
    _CONSTRAINED_SCHEMA = {
        "type": "json_schema",
        "json_schema": {
            "name": "diagnosis",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string", "enum": ["A", "B"]}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
    }

    def predict_diagnosis_constrained(
        self, messages: List[Dict[str, str]], class_names: dict,
    ) -> Tuple[int, str, Optional[float]]:
        """Grammar-constrained binary decoding (LM Studio only).

        Implements y_hat = argmax_{y in {A,B}} P(y | prompt): decoding is restricted
        to a JSON object whose single field is A or B, at temperature 0. The
        top-k logprobs at the answer token give P(B) / (P(A) + P(B)), a continuous
        melanoma score usable for ROC analysis.

        Returns:
            (predicted_class_index, raw_response, p_option_b or None).
        """
        import requests
        if self.backend != "lmstudio":
            raise ValueError("Constrained decoding is implemented for the LM Studio backend only.")
        # 64 tokens: some models (Mistral-7B-Instruct) lay the JSON out over
        # several lines and need more than 20 tokens to close it. Models that
        # finish sooner stop at the same point, so their outputs do not change.
        data = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0,
            "response_format": self._CONSTRAINED_SCHEMA,
            "logprobs": True,
            "top_logprobs": 20,
        }
        # Retry transient server errors (e.g. HTTP 400 while LM Studio reloads
        # a model); decoding is deterministic, so a retry cannot change the answer.
        for attempt in range(4):
            response = requests.post("http://localhost:1234/v1/chat/completions", json=data, timeout=300)
            if response.ok:
                choice = response.json()["choices"][0]
                content = choice["message"].get("content", "") or ""
                try:
                    letter = json.loads(content)["answer"]
                    break
                except (ValueError, KeyError):
                    print(f"[constrained] unparsable reply {content!r} "
                          f"(finish_reason={choice.get('finish_reason')}), attempt {attempt + 1}")
            else:
                print(f"[constrained] HTTP {response.status_code}: {response.text[:200]}, attempt {attempt + 1}")
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("Constrained decoding failed after 4 attempts.")

        # Locate the answer token and read the A/B logprobs from its top-k list.
        p_b = None
        for tok in (choice.get("logprobs") or {}).get("content") or []:
            if tok["token"].strip() == letter:
                lp = {"A": None, "B": None}
                for alt in tok.get("top_logprobs", []):
                    t = alt["token"].strip()
                    if t in lp and lp[t] is None:
                        lp[t] = alt["logprob"]
                if lp["A"] is None and lp["B"] is None:
                    break
                # A letter missing from the top-k has negligible probability.
                la = lp["A"] if lp["A"] is not None else -1e4
                lb = lp["B"] if lp["B"] is not None else -1e4
                p_b = float(np.exp(lb) / (np.exp(la) + np.exp(lb)))
                break

        letters = {chr(ord("A") + i): cls_idx for i, (cls_idx, _) in enumerate(sorted(class_names.items()))}
        return letters[letter], content, p_b

    # -----------------------------------------------------------------
    # Diagnosis prediction
    # -----------------------------------------------------------------

    def predict_diagnosis_sc(
        self,
        prompt: str,
        class_names: dict,
        messages: Optional[List[Dict[str, str]]] = None,
        n_samples: int = 5,
        temperature: float = 0.7,
    ) -> Tuple[int, str]:
        """CoT-SC: Run LLM n_samples times with temperature, majority vote.

        Returns:
            (predicted_class_index, summary_of_votes).
        """
        import requests as req
        from collections import Counter

        votes = []
        responses = []

        for i in range(n_samples):
            # Use LM Studio direct with temperature > 0
            if messages and self.backend != "local":
                if self.backend == "lmstudio":
                    data = {
                        "model": self.model_id,
                        "messages": messages,
                        "max_tokens": self.max_new_tokens,
                        "temperature": temperature,
                    }
                    try:
                        r = req.post("http://localhost:1234/v1/chat/completions",
                                     json=data, timeout=300)
                        r.raise_for_status()
                        result = r.json()
                        response = result["choices"][0]["message"].get("content", "").strip()
                    except Exception:
                        response = ""
                else:
                    response = self.generate_from_messages(messages)
            else:
                response = self.generate(prompt)

            responses.append(response)
            # Parse this response
            pred, _ = self._parse_response(response, class_names)
            votes.append(pred)

        # Majority vote
        vote_counts = Counter(votes)
        winner = vote_counts.most_common(1)[0][0]
        summary = f"SC votes: {dict(vote_counts)} -> {winner}"
        return winner, summary

    def predict_diagnosis(
        self,
        prompt: str,
        class_names: dict,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[int, str]:
        """Generate and parse diagnosis into class label.

        Args:
            prompt: Full prompt string (used for local models or as fallback).
            class_names: Dict mapping class_index → class_name.
            messages: Optional structured messages [{role, content}, ...].
                      Preferred for API backends (system/user role separation).

        Returns:
            (predicted_class_index, raw_llm_response).
        """
        if messages and self.backend != "local":
            response = self.generate_from_messages(messages)
        else:
            response = self.generate(prompt)

        return self._parse_response(response, class_names)

    def _parse_response(
        self, response: str, class_names: dict
    ) -> Tuple[int, str]:
        """Parse an LLM response string into a class prediction."""
        option_map = {}
        for i, (cls_idx, cls_name) in enumerate(sorted(class_names.items())):
            letter = chr(ord("A") + i)
            option_map[letter] = cls_idx
            option_map[cls_name.lower()] = cls_idx

        # Strip markdown bold/italic formatting (e.g., **B** → B, *A* → A)
        response_clean = re.sub(r'\*+', '', response.strip()).strip().upper()

        # For CoT responses, check for "Answer: B" pattern first
        answer_match = re.search(r'ANSWER[:\s]+([A-E])', response_clean)
        if answer_match:
            letter = answer_match.group(1)
            if letter in option_map:
                return option_map[letter], response

        # 1. Exact start: "A", "B", "A.", "A)"
        match = re.match(r"^([A-E])[\s.)\-,:]", response_clean)
        if not match:
            match = re.match(r"^([A-E])$", response_clean)
        if match:
            letter = match.group(1)
            if letter in option_map:
                return option_map[letter], response

        # 2. Search for a standalone option letter: "The answer is A".
        # Matched case-sensitively on the original text: matching the upper-cased
        # text turned the English article "a" into option A (R1 bug).
        response_nomd = re.sub(r'\*+', '', response.strip())
        for letter in ["A", "B", "C", "D", "E"]:
            if letter in option_map:
                if re.search(r'(?:^|\s)' + letter + r'(?:[\s.)\-,:]|$)', response_nomd):
                    return option_map[letter], response

        # 3. Fallback: search for class name in response
        response_lower = response.lower()
        for cls_name, cls_idx in option_map.items():
            if isinstance(cls_name, str) and cls_name in response_lower:
                return cls_idx, response

        # Default to class 0 if parsing fails
        print(f"  Warning: Could not parse LLM response: {repr(response)}")
        return 0, response
