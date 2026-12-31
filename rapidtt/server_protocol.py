"""OpenAI / vLLM request validation and response shapes for the RapidTT server (standard library only)."""
from __future__ import annotations

import json
import math
import os
import secrets
import string
import time
from dataclasses import dataclass, field

from .host_sampler import SamplingParams
from .spec import MODEL

CONTEXT, VOCAB = MODEL.context, MODEL.vocab
_ALNUM = string.ascii_letters + string.digits


class APIError(Exception):
    """An error with an OpenAI error envelope."""

    def __init__(self, status: int, message: str, type: str = 'invalid_request_error', code: str | None = None,
                 param: str | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.param = status, message, type, code, param
        self.headers = headers or {}

    def body(self) -> dict:
        return {'error': {'message': self.message, 'type': self.type, 'param': self.param,
                          'code': self.code if self.code is not None else self.status}}

    def anthropic(self) -> dict:
        kind = {400: 'invalid_request_error', 401: 'authentication_error', 403: 'permission_error',
                404: 'not_found_error', 413: 'request_too_large', 429: 'rate_limit_error',
                503: 'overloaded_error', 529: 'overloaded_error'}.get(self.status, 'api_error')
        return {'type': 'error', 'error': {'type': kind, 'message': self.message}}


def bad(message, param=None):
    return APIError(400, message, 'invalid_request_error', None, param)


def rid(prefix):
    return prefix + ''.join(secrets.choice(_ALNUM) for _ in range(24))


def now():
    return int(time.time())


# ---- field validation ----------------------------------------------------------------------------------------

def _num(body, name, default, lo, hi, *, integer=False):
    v = body.get(name, default)
    if v is None:
        return default
    if isinstance(v, bool):
        raise bad(f'{name} must be a number', name)
    if integer:
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if type(v) is not int:
            raise bad(f'{name} must be an integer', name)
    elif not isinstance(v, (int, float)) or not math.isfinite(v):
        raise bad(f'{name} must be a number', name)
    if not lo <= v <= hi:
        raise bad(f'{name} must be between {lo} and {hi}, got {v}', name)
    return v


def _bool(body, name, default=False):
    v = body.get(name, default)
    if v is None:
        return default
    if type(v) is not bool:
        raise bad(f'{name} must be a boolean', name)
    return v


def _stops(body):
    stop = body.get('stop')
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        raise bad('stop must be a string or an array of strings', 'stop')
    if len(stop) > 64:
        raise bad('at most 64 stop sequences are supported', 'stop')
    return [s for s in stop if s]


@dataclass
class Common:
    """Fields shared by chat and text completions after validation."""
    model: str
    stream: bool
    include_usage: bool
    continuous_usage: bool
    max_tokens: int | None
    n: int
    params: SamplingParams
    stop: list
    include_stop: bool
    skip_special: bool
    cache: bool
    priority: int = 0
    return_ids: bool = False
    extra: dict = field(default_factory=dict)


def merge_extra_body(body: dict) -> dict:
    """Some clients send OpenAI SDK ``extra_body`` literally; vLLM-style fields live at the top level."""
    extra = body.get('extra_body')
    if isinstance(extra, dict):
        body = {**extra, **{k: v for k, v in body.items() if k != 'extra_body'}}
    return body


def common(body: dict, served: str, sampling: dict, *, legacy_logprobs=False, default_max=None) -> Common:
    """``sampling``: what holds where a request says nothing."""
    model = body.get('model')
    if model is not None and not isinstance(model, str):
        raise bad('model must be a string', 'model')
    stream = _bool(body, 'stream')
    so = body.get('stream_options') or {}
    if not isinstance(so, dict):
        raise bad('stream_options must be an object', 'stream_options')
    if so and not stream:
        raise bad('stream_options is only allowed with stream=true', 'stream_options')
    mt = body.get('max_completion_tokens', body.get('max_tokens', default_max))
    if mt is not None:
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
            raise bad('max_tokens must be a positive integer', 'max_tokens')
        if mt > CONTEXT:
            raise bad(f'max_tokens must be at most {CONTEXT}', 'max_tokens')
    n = _num(body, 'n', 1, 1, 16, integer=True)
    best_of = body.get('best_of')
    if best_of is not None and best_of != n:
        raise bad('best_of is not supported (use n)', 'best_of')
    if body.get('use_beam_search'):
        raise bad('beam search is not supported', 'use_beam_search')
    temperature = _num(body, 'temperature', sampling['temperature'], 0, 100)
    top_p = _num(body, 'top_p', sampling.get('top_p', 1.0), 0, 1)
    if top_p == 0:
        raise bad('top_p must be greater than 0', 'top_p')
    top_k = _num(body, 'top_k', sampling.get('top_k', 0), -1, VOCAB, integer=True)
    min_p = _num(body, 'min_p', sampling.get('min_p', 0.0), 0, 1)
    rep = _num(body, 'repetition_penalty', 1.0, 0.01, 100)
    pres = _num(body, 'presence_penalty', 0.0, -2, 2)
    freq = _num(body, 'frequency_penalty', 0.0, -2, 2)
    seed = body.get('seed')
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise bad('seed must be an integer', 'seed')
    if seed is not None and not -(1 << 63) <= seed < (1 << 64):
        raise bad('seed is out of range', 'seed')
    bias = body.get('logit_bias') or {}
    if not isinstance(bias, dict):
        raise bad('logit_bias must be an object', 'logit_bias')
    logit_bias = {}
    for k, v in bias.items():
        try:
            tok = int(k)
        except (TypeError, ValueError):
            raise bad('logit_bias keys must be token IDs', 'logit_bias') from None
        if not 0 <= tok < VOCAB or isinstance(v, bool) or not isinstance(v, (int, float)) or not -100 <= v <= 100:
            raise bad('logit_bias maps token IDs to values in [-100, 100]', 'logit_bias')
        logit_bias[tok] = float(v)
    if legacy_logprobs:
        lp = body.get('logprobs')
        if lp is not None and (isinstance(lp, bool) or not isinstance(lp, int) or not 0 <= lp <= 20):
            raise bad('logprobs must be an integer between 0 and 20', 'logprobs')
        logprobs, top = lp is not None, (lp or 0)
    else:
        logprobs = _bool(body, 'logprobs')
        top = _num(body, 'top_logprobs', 0, 0, 20, integer=True)
        if top and not logprobs:
            raise bad('top_logprobs requires logprobs=true', 'top_logprobs')
    stop_ids = body.get('stop_token_ids') or []
    if not isinstance(stop_ids, list) or any(type(t) is not int or not 0 <= t < VOCAB for t in stop_ids):
        raise bad('stop_token_ids must be an array of token IDs', 'stop_token_ids')
    min_tokens = _num(body, 'min_tokens', 0, 0, CONTEXT, integer=True)
    params = SamplingParams(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k),
                            min_p=float(min_p), repetition_penalty=float(rep), presence_penalty=float(pres),
                            frequency_penalty=float(freq), logit_bias=logit_bias, seed=seed,
                            logprobs=logprobs, top_logprobs=int(top), ignore_eos=_bool(body, 'ignore_eos'),
                            min_tokens=int(min_tokens), stop_token_ids=tuple(stop_ids))
    try:
        params.validate()
    except ValueError as exc:
        raise bad(str(exc)) from None
    return Common(model=model or served, stream=stream, include_usage=bool(so.get('include_usage')),
                  continuous_usage=bool(so.get('continuous_usage_stats')), max_tokens=mt, n=n, params=params,
                  stop=_stops(body), include_stop=_bool(body, 'include_stop_str_in_output'),
                  skip_special=_bool(body, 'skip_special_tokens', True), cache=_bool(body, 'cache', True),
                  priority=int(_num(body, 'priority', 0, -(1 << 31), 1 << 31, integer=True)),
                  return_ids=_bool(body, 'return_token_ids'))


def usage(prompt_tokens, completion_tokens, cached=0, reasoning=None):
    out = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens,
           'total_tokens': prompt_tokens + completion_tokens,
           'prompt_tokens_details': {'cached_tokens': cached}}
    if reasoning is not None:
        out['completion_tokens_details'] = {'reasoning_tokens': reasoning}
    return out


def tool_choice(body, tools):
    """Normalise tool_choice (and the legacy function_call). Returns 'none' | 'auto' | 'required' | name."""
    choice = body.get('tool_choice', body.get('function_call'))
    if choice is None:
        return 'auto'
    if isinstance(choice, str):
        if choice not in ('none', 'auto', 'required'):
            raise bad("tool_choice must be 'none', 'auto', 'required' or a named function", 'tool_choice')
        if choice == 'required' and not tools:
            raise bad('tool_choice=required needs tools', 'tool_choice')
        return choice
    if isinstance(choice, dict):
        fn = choice.get('function') if choice.get('type', 'function') == 'function' else None
        name = (fn or {}).get('name') if isinstance(fn, dict) else choice.get('name')
        if not isinstance(name, str) or not name:
            raise bad('named tool_choice needs function.name', 'tool_choice')
        if not tools or not any(t['function']['name'] == name for t in tools):
            raise bad(f'tool_choice names an unknown function {name!r}', 'tool_choice')
        return {'name': name}
    raise bad('invalid tool_choice', 'tool_choice')


def legacy_functions(body):
    fns = body.get('functions')
    if fns is None or body.get('tools') is not None:
        return body.get('tools')
    if not isinstance(fns, list):
        raise bad('functions must be an array', 'functions')
    return [{'type': 'function', 'function': f} for f in fns]


def response_format(body):
    rf = body.get('response_format')
    if rf is None:
        return None
    if not isinstance(rf, dict) or rf.get('type') not in ('text', 'json_object', 'json_schema'):
        raise bad("response_format.type must be 'text', 'json_object' or 'json_schema'", 'response_format')
    if rf['type'] == 'text':
        return None
    if rf['type'] == 'json_schema':
        js = rf.get('json_schema')
        if not isinstance(js, dict) or not isinstance(js.get('schema', {}), dict):
            raise bad('response_format.json_schema.schema must be an object', 'response_format')
        return js.get('schema') or {'type': 'object'}
    return {'type': 'object'}


def response_format_grammar(body) -> str | None:
    schema = response_format(body)
    if schema is None:
        return None
    rf = body['response_format']
    if rf['type'] == 'json_schema':
        js = rf['json_schema']
        if 'strict' in js and type(js['strict']) is not bool:
            raise bad('response_format.json_schema.strict must be a boolean', 'response_format')
        if not js.get('strict', os.environ.get('RAPIDTT_STRICT_JSON_DEFAULT') == '1'):
            return None
    return json.dumps(schema, separators=(',', ':'))


def logprobs_chat(tok, entries):
    """OpenAI chat logprobs content entries from (token, lp, [(id, lp), ...])."""
    out = []
    for t, lp, top in entries:
        out.append({'token': tok.token_text(t), 'logprob': lp, 'bytes': tok.token_bytes(t),
                    'top_logprobs': [{'token': tok.token_text(i), 'logprob': v, 'bytes': tok.token_bytes(i)}
                                     for i, v in top]})
    return out


def logprobs_legacy(tok, entries, offset):
    tokens, lps, tops, offsets = [], [], [], []
    for t, lp, top in entries:
        s = tok.token_text(t)
        tokens.append(s)
        lps.append(lp)
        d = {}
        for i, v in top:
            d.setdefault(tok.token_text(i), v)
        tops.append(d)
        offsets.append(offset)
        offset += len(s)
    return {'tokens': tokens, 'token_logprobs': lps, 'top_logprobs': tops, 'text_offset': offsets}, offset


def finish_reason(engine_finish, tool_calls=False):
    if engine_finish == 'length':
        return 'length'
    return 'tool_calls' if tool_calls else 'stop'


def model_card(served, created, root=None, max_len=CONTEXT, images=False):
    return {'id': served, 'object': 'model', 'created': created, 'owned_by': 'rapidtt',
            'root': root or served, 'parent': None, 'max_model_len': max_len,
            'architecture': {'input_modalities': ['text', 'image'] if images else ['text'], 'output_modalities': ['text']},
            'permission': [{'id': rid('modelperm-'), 'object': 'model_permission', 'created': created,
                            'allow_create_engine': False, 'allow_sampling': True, 'allow_logprobs': True,
                            'allow_search_indices': False, 'allow_view': True, 'allow_fine_tuning': False,
                            'organization': '*', 'group': None, 'is_blocking': False}]}


def coalesce(deltas):
    """Merge adjacent deltas of the same channel (and tool index) into one."""
    out = []
    for d in deltas:
        if out and d.kind == out[-1].kind and d.kind in ('reasoning', 'content'):
            out[-1].text += d.text
        elif out and d.kind == 'tool_args' and out[-1].kind == 'tool_args' and out[-1].index == d.index:
            out[-1].text += d.text
        else:
            out.append(type(d)(**vars(d)))
    return out
