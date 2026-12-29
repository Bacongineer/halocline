"""Tool generation bounds and progress on the JSON-argument dialect, without a model."""
import json
import threading
import unittest
import urllib.request
from unittest.mock import patch

from serve.api import logprobs
from serve.api.openai import openai_chunks, openai_collect
from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import Mistral5
from serve.service import Service
from serve.util.text import ByteTokenizer


class Tokens(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"]

    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


HEAD = '[TOOL_CALLS]edit[ARGS]'
CALL = HEAD + '{"path":"a"}'
TOOLS = [{"name": "edit", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


def service(script):
    tok = Tokens()
    dialect = Mistral5()
    engine = MockEngine(tok, script + '</s>', max_context=100000, batch=2)
    return Service(engine, tok, dialect.template(), dialect=dialect)


def chat(svc, limit=90000):
    return openai_chunks(svc, {}, [1], True, TOOLS, limit, threading.Event())


class ToolGeneration(unittest.TestCase):
    def test_buffered_progress_is_per_slot_and_clears(self):
        partial = HEAD + '{"path":"é'
        svc = service(partial + '"}')
        script = svc.engine.script
        script.insert(len(svc.tok.encode(partial, parse_special=True)), None)
        gen = chat(svc)
        self.addCleanup(gen.close)
        self.assertEqual(next(gen)['choices'][0]['delta']['role'], 'assistant')
        self.assertIsNone(next(gen))
        active, idle = svc.slot_table()[0]
        self.assertEqual((active['state'], active.get('parser_state'), active.get('tool'), active.get('tool_argument_chars')),
                         ('decoding', 'call', 'edit', len('{"path":"é')))
        self.assertNotIn('é', str(active))
        self.assertEqual(svc.metrics()['live']['phase'], 'writing a tool call: edit')
        self.assertEqual((idle['parser_state'], idle['tool'], idle['tool_argument_chars']), (None, None, 0))
        reply = openai_collect(gen)['choices'][0]
        self.assertEqual(reply['finish_reason'], 'tool_calls')
        self.assertEqual(json.loads(reply['message']['tool_calls'][0]['function']['arguments']), {'path': 'é'})
        done = svc.slot_table()[0][0]
        self.assertEqual((done['state'], done['parser_state'], done['tool'], done['tool_argument_chars']),
                         ('idle', None, None, 0))

    def limited(self, script, completed):
        svc = service(script)
        try:
            choice = openai_collect(chat(svc))['choices'][0]
        except EngineError as exc:
            self.fail(f'expected a length finish, not an engine failure: {exc}')
        self.assertEqual(choice['finish_reason'], 'length')
        self.assertIsNone(choice['message']['content'])
        self.assertEqual(len(choice['message'].get('tool_calls', [])), completed)
        self.assertEqual(svc.history[-1]['finish'], 'length')
        self.assertFalse(any(row['is_processing'] for row in svc.slot_table()[0]))
        self.assertEqual(svc.engine.busy, 0)
        return svc

    def test_limits_stop_generation_without_publishing_an_incomplete_call(self):
        for case, script, completed in [('calls', CALL * 8, 7), ('string', HEAD + '{"path":"' + 'abc' * 900, 0),
                                        ('array', HEAD + '{"path":[' + ','.join(['0'] * 2000) + ']}', 0),
                                        ('separator', CALL + '\n' * 300, 1)]:
            with self.subTest(case=case):
                self.limited(script, completed)

    def test_rejected_tool_tokens_have_no_logprob_channel(self):
        for script, visible in [(CALL * 8, 7), (HEAD + '{"path":"' + 'abc' * 900, 0)]:
            with self.subTest(visible=visible):
                svc = service(script)
                svc.engine.script[:] = [logprobs.token(t, (t, -1.0, [])) for t in svc.engine.script]
                chunks = openai_chunks(svc, {logprobs.REQUEST_KEY: 0}, [1], True, TOOLS, 4096, threading.Event())
                choice = openai_collect(chunks)['choices'][0]
                self.assertEqual(choice['finish_reason'], 'length')
                self.assertEqual(len(choice['logprobs']['content']), 0)
                self.assertEqual(len(choice['logprobs'].get('tool_calls', [])), visible)

    def test_tool_budget_counts_tokens_not_reasoning_or_answer_text(self):
        long = ''.join(f'{i:04d}' for i in range(8500))
        svc = self.limited(HEAD + '{"path":"' + long + '"}', 0)
        self.assertEqual(svc.history[-1]['output_tokens'], 32769)
        ok = service('[THINK]' + long + '[/THINK]' + long + CALL)
        self.assertEqual(openai_collect(chat(ok))['choices'][0]['finish_reason'], 'tool_calls')

    def test_distinct_calls_and_smaller_request_limit(self):
        script = ''.join(HEAD + json.dumps({'path': str(i)}) for i in range(129))
        self.limited(script, 128)
        reply = openai_collect(chat(service(CALL * 7 + HEAD + '{"path":"b"}' + CALL)))['choices'][0]
        self.assertEqual(len(reply['message']['tool_calls']), 9)
        self.assertEqual(reply['finish_reason'], 'tool_calls')
        self.assertEqual(openai_collect(chat(service(CALL * 8), 25))['choices'][0]['finish_reason'], 'length')

    def test_apis_report_a_length_finish_and_release_the_slot(self):
        self.check_apis(CALL * 8, False)

    def test_apis_do_not_publish_partial_arguments_or_logprobs(self):
        self.check_apis(HEAD + '{"path":[' + ','.join(['0'] * 2000) + ']}', True)

    def check_apis(self, script, with_logprobs):
        svc = service(script)
        if with_logprobs:
            svc.engine.script[:] = [logprobs.token(t, (t, -1.0, [])) for t in svc.engine.script]
        with patch('serve.handler.Router.start_telemetry'):
            server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}/v1/'
        for route in ('chat/completions', 'messages', 'responses'):
            body = {'model': 'halo', 'messages': [{'role': 'user', 'content': 'test'}], 'max_tokens': 2048}
            if route == 'responses':
                body = {'model': 'halo', 'input': 'test', 'max_output_tokens': 2048,
                        'tools': [{'type': 'function', **TOOLS[0]}]}
            elif route == 'messages':
                body['tools'] = [{'name': 'edit', 'input_schema': TOOLS[0]['parameters']}]
            else:
                body['tools'] = [{'type': 'function', 'function': TOOLS[0]}]
            if with_logprobs:
                if route == 'responses':
                    body['include'] = ['message.output_text.logprobs']
                else:
                    body['logprobs'] = True
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    req = urllib.request.Request(url + route, json.dumps(dict(body, stream=stream)).encode(),
                                                 {'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'})
                    with urllib.request.urlopen(req, timeout=5) as response:
                        self.assertEqual(response.status, 200)
                        raw = response.read().decode()
                        if with_logprobs:
                            self.assertEqual(raw.count('"logprob":'), 0)
                            self.assertNotIn('0,0,0,0', raw)
                        if stream:
                            events = [json.loads(s[6:]) for s in raw.splitlines() if s.startswith('data: {')]
                            self.assertFalse(any(e.get('error') for e in events))
                            if route == 'messages':
                                self.assertEqual(events[-1]['type'], 'message_stop')
                                last = events[-2]['delta']
                            elif route == 'responses':
                                self.assertEqual(events[-1]['type'], 'response.incomplete')
                                last = events[-1]['response']
                            else:
                                last = events[-1]
                        else:
                            last = json.loads(raw)
                    if route == 'messages':
                        self.assertEqual(last['stop_reason'], 'max_tokens')
                    elif route == 'responses':
                        self.assertEqual(last['status'], 'incomplete')
                        self.assertEqual(last['incomplete_details']['reason'], 'max_output_tokens')
                    else:
                        self.assertEqual(last['choices'][0]['finish_reason'], 'length')
                    self.assertEqual(svc.engine.busy, 0)
