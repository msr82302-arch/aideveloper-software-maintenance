import json
from typing import Any, Dict, List, Optional

import pytest
from aiconfig.Config import AIConfigRuntime
from aiconfig.default_parsers.parameterized_model_parser import (
    ParameterizedModelParser,
)
from aiconfig.model_parser import InferenceOptions
from aiconfig.registry import ModelParserRegistry
from aiconfig.schema import (
    EXCLUDE_OPTIONS,
    AIConfig,
    ExecuteResult,
    Output,
    Prompt,
    PromptMetadata,
)
from aiconfig.util.params import resolve_prompt


class _DummyBatchParser(ParameterizedModelParser):
    def id(self) -> str:
        return "dummy-batch-model"

    async def serialize(
        self,
        prompt_name: str,
        data: Any,
        ai_config: "AIConfigRuntime",
        parameters: Optional[Dict] = None,
        **kwargs,
    ) -> List[Prompt]:
        return [Prompt(name=prompt_name, input=str(data))]

    async def deserialize(
        self,
        prompt: Prompt,
        aiconfig: "AIConfigRuntime",
        params: Optional[Dict] = None,
    ) -> Dict:
        resolved = resolve_prompt(prompt, params or {}, aiconfig)
        return {"model": self.id(), "prompt": resolved}

    async def run_inference(
        self,
        prompt: Prompt,
        aiconfig: AIConfig,
        options: Optional[InferenceOptions] = None,
        parameters: Optional[Dict] = None,
    ) -> List[Output]:
        completion = await self.deserialize(prompt, aiconfig, parameters)
        out = ExecuteResult(
            output_type="execute_result",
            execution_count=0,
            data=f"echo:{completion['prompt']}",
            metadata={},
        )
        prompt.outputs = [out]
        return [out]

    def get_output_text(
        self,
        prompt: Prompt,
        aiconfig: "AIConfigRuntime",
        output: Optional[Output] = None,
    ) -> str:
        target = output or aiconfig.get_latest_output(prompt)
        return str(target.data) if target else ""


class _BadCountBatchParser(_DummyBatchParser):
    async def run_batch(
        self, prompt, aiconfig, parameters_list, options=None, **kwargs
    ):
        return []  # Intentionally mismatched count


@pytest.mark.asyncio
async def test_run_batch_preserves_order_and_isolates_copies():
    parser = _DummyBatchParser()
    ModelParserRegistry.register_model_parser(parser, ["dummy-batch-model"])
    try:
        config = AIConfigRuntime.create("BatchTest")
        config.add_prompt(
            "p1",
            Prompt(
                name="p1",
                input="Hello {{name}}",
                metadata=PromptMetadata(model="dummy-batch-model"),
            ),
        )

        params_list = [{"name": "Alice"}, {"name": "Bob"}, {"name": "Cara"}]
        results = await config.run_batch("p1", params_list)

        assert len(results) == 3
        for idx, expected_name in enumerate(["Alice", "Bob", "Cara"]):
            outputs, resolved, params_used = results[idx]
            assert params_used == {"name": expected_name}
            assert resolved == {
                "model": "dummy-batch-model",
                "prompt": f"Hello {expected_name}",
            }
            assert outputs[0].data == f"echo:Hello {expected_name}"

        # Original config remains unpopulated by any deep-copied batch outputs
        assert not config.get_prompt("p1").outputs
    finally:
        ModelParserRegistry.remove_model_parser("dummy-batch-model")


@pytest.mark.asyncio
async def test_run_batch_with_dependencies_and_multiple_prompts():
    parser = _DummyBatchParser()
    ModelParserRegistry.register_model_parser(parser, ["dummy-batch-model"])
    try:
        config = AIConfigRuntime.create("BatchDagTest")
        config.add_prompt(
            "step1",
            Prompt(
                name="step1",
                input="City={{city}}",
                metadata=PromptMetadata(model="dummy-batch-model"),
            ),
        )
        config.add_prompt(
            "step2",
            Prompt(
                name="step2",
                input="Plan for {{step1.output}}",
                metadata=PromptMetadata(model="dummy-batch-model"),
            ),
        )

        results = await config.run_batch(
            "step2",
            [{"city": "NYC"}, {"city": "LA"}],
            run_with_dependencies=True,
        )

        assert results[0][0][0].data == "echo:Plan for echo:City=NYC"
        assert results[1][0][0].data == "echo:Plan for echo:City=LA"
        assert results[0][1]["prompt"] == "Plan for echo:City=NYC"
        assert results[1][1]["prompt"] == "Plan for echo:City=LA"
    finally:
        ModelParserRegistry.remove_model_parser("dummy-batch-model")


@pytest.mark.asyncio
async def test_run_batch_raises_on_mismatched_result_count():
    parser = _BadCountBatchParser()
    ModelParserRegistry.register_model_parser(parser, ["bad-batch-model"])
    try:
        config = AIConfigRuntime.create("BadBatchTest")
        config.add_prompt(
            "p1",
            Prompt(
                name="p1",
                input="Hi {{x}}",
                metadata=PromptMetadata(model="bad-batch-model"),
            ),
        )
        with pytest.raises(ValueError, match="Expected 2 batch results"):
            await config.run_batch("p1", [{"x": 1}, {"x": 2}])
    finally:
        ModelParserRegistry.remove_model_parser("bad-batch-model")


def test_to_string_does_not_mutate_shared_exclude_options():
    original_snapshot = dict(EXCLUDE_OPTIONS)
    config = AIConfigRuntime.create("ExcludeTest")
    config.add_prompt(
        "p1",
        Prompt(
            name="p1",
            input="Hi",
            outputs=[
                ExecuteResult(
                    output_type="execute_result",
                    execution_count=0,
                    data="out",
                    metadata={},
                )
            ],
        ),
    )

    without_outputs = json.loads(config.to_string(include_outputs=False))
    with_outputs = json.loads(config.to_string(include_outputs=True))

    assert "outputs" not in without_outputs["prompts"][0]
    assert len(with_outputs["prompts"][0]["outputs"]) == 1
    assert EXCLUDE_OPTIONS == original_snapshot