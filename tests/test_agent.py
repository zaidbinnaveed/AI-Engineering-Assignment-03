"""Check the agent state machine with scripted model decisions and real MCP."""

import json
from pathlib import Path
import unittest

from kettle.__main__ import CHALLENGE
from kettle.assistant import SAFE_STOP, UNSPECIFIED, answer, focused_evidence, grounded_quote, trace
from kettle.protocol import session


def action(name, arguments):
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class ScriptedModel:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.history = []
        self.tools = []

    async def decide(self, messages, tools, *, response_schema=None):
        self.history.append(list(messages))
        self.tools.append(tools)
        return next(self.decisions)


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def test_challenge_evidence_preserves_animal_policy_scope(self):
        faq = Path(__file__).resolve().parents[1] / "data" / "documents" / "faq.txt"
        observation = {"source": faq.name, "text": faq.read_text(encoding="utf-8")}
        context = focused_evidence(CHALLENGE, [
            {"role": "tool", "content": json.dumps(observation)},
        ])
        self.assertIn("does not specify a pet-cat policy", context)
        self.assertIn("Dogs are welcome on the small terrace", context)
        self.assertNotIn("Cats are welcome", context)

    def test_quote_must_match_retrieved_source(self):
        passages = [{"source": "faq.txt", "text": "Dogs are welcome on the terrace."}]
        invented = '{"source":"faq.txt","quote":"Cats are welcome on the terrace."}'
        self.assertEqual(grounded_quote(invented, passages), UNSPECIFIED)

    async def test_challenge_observations_reach_the_next_decision(self):
        final = (
            "Dogs can use the terrace and assistance animals are welcome anywhere. "
            "The FAQ gives no policy for pet cats [faq.txt]. "
            "Food includes plates, sandwiches and pastries [menu_food.txt]. "
            "Tell staff about allergies before ordering. The shared kitchen cannot "
            "guarantee items are free from traces [allergens.txt]."
        )
        model = ScriptedModel(
            action("get_document", {"name": "faq.txt"}),
            action("get_document", {"name": "menu_food.txt"}),
            action("get_document", {"name": "allergens.txt"}),
            {"content": final},
        )
        async with session(preload=False) as (client, _):
            print("\nScripted decisions with real MCP observations. Question:", CHALLENGE)
            response = await answer(client, model, CHALLENGE, 7, emit=trace)
            self.assertEqual(response, final)
            for available in model.tools:
                self.assertEqual({tool["function"]["name"] for tool in available},
                                 {"search", "get_document", "list_documents"})
        for index, filename in enumerate(("faq.txt", "menu_food.txt", "allergens.txt"), 1):
            observation = next(message for message in reversed(model.history[index])
                               if message["role"] == "tool")
            self.assertEqual(observation["role"], "tool")
            self.assertEqual(json.loads(observation["content"])["source"], filename)

    async def test_invalid_calls_errors_and_limit(self):
        model = ScriptedModel(
            action("unknown", {}),
            action("get_document", "{bad"),
            action("get_document", {"name": 42}),
            action("get_document", {"name": "absent.txt"}),
        )
        events = []
        async with session(preload=False) as (client, _):
            result = await answer(client, model, "What food is available?", 4,
                                  emit=lambda *args: events.append(args))
        self.assertEqual(result, SAFE_STOP)
        errors = [value["error"] for _, event, value in events if event == "observation"]
        self.assertEqual(len(errors), 4)
        self.assertIn("Unknown tool", errors[0])
        self.assertIn("MCP tool error", errors[3])
        self.assertEqual(events[-1][1], "safe_stop")

    async def test_one_shot_gets_one_observation_then_disables_tools(self):
        model = ScriptedModel(
            action("search", {"query": "When do you open Sunday?", "top_k": 1}),
            {"content": '{"source":"hours_access.txt","quote":"Sunday: 9:00 to 17:00"}'},
        )
        async with session() as (client, _):
            result = await answer(client, model, "When do you open Sunday?", 2,
                                  one_shot=True, emit=lambda *args: None)
        self.assertIn("9:00", result)
        self.assertTrue(model.tools[0])
        self.assertEqual(model.tools[1], [])
        self.assertIn("WHEN WE ARE OPEN", model.history[1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
