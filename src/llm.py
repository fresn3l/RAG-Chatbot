"""
Local LLM for RAG: FLAN-T5 (seq2seq) or fallback to Hugging Face pipeline.
"""

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import BaseLLM
from langchain_core.outputs import Generation, GenerationChunk, LLMResult

from src.config import RAG_LLM_MODEL


class T5Seq2SeqLLM(BaseLLM):
    """LangChain LLM wrapper for T5/FLAN-T5 using AutoModelForSeq2SeqLM."""

    model_name: str = "google/flan-t5-base"
    max_length: int = 512
    _model = None
    _tokenizer = None

    @property
    def _llm_type(self) -> str:
        return "t5_seq2seq"

    def _call(
        self,
        prompt: str,
        stop: None = None,
        run_manager=None,
        **kwargs,
    ) -> str:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=min(256, self.max_length),
            do_sample=False,
        )
        text = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        return text.strip()

    def _stream(self, prompt: str, stop=None, run_manager=None, **kwargs):
        text = self._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
        yield GenerationChunk(text=text)

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> LLMResult:
        generations = []
        for prompt in prompts:
            text = self._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
            generations.append([Generation(text=text)])
        return LLMResult(generations=generations)


def get_llm(model_name: str = RAG_LLM_MODEL, max_length: int = 512) -> BaseLLM:
    """
    Return a local LLM. Prefers FLAN-T5 (seq2seq) for Q&A; no API key required.
    """
    # Prefer T5/FLAN-T5 for question-answering (seq2seq)
    if "flan-t5" in model_name.lower() or "t5" in model_name.lower():
        return T5Seq2SeqLLM(model_name=model_name, max_length=max_length)
    # Fallback: Hugging Face pipeline (e.g. text-generation)
    from langchain_community.llms import HuggingFacePipeline
    from transformers import pipeline

    try:
        pipe = pipeline(
            "text2text-generation",
            model=model_name,
            max_length=max_length,
        )
    except (KeyError, ValueError):
        pipe = pipeline(
            "text-generation",
            model=model_name,
            max_length=max_length,
        )
    return HuggingFacePipeline(pipeline=pipe)
