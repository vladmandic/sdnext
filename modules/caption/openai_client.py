import base64
import io
import time
import httpx
from modules import shared
from modules.logger import log


MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 180
RETRY_BACKOFF = 1


def _completion_url(endpoint: str) -> str:
    url = httpx.URL(endpoint.strip())
    path = url.path.rstrip('/')
    if path.endswith('/chat/completions'):
        pass
    elif path.endswith('/v1'):
        path += '/chat/completions'
    else:
        path += '/v1/chat/completions'
    return str(url.copy_with(path=path))


def _unsupported_reasoning_effort(response, payload: dict) -> bool:
    if response.status_code not in (400, 422) or 'reasoning_effort' not in payload:
        return False
    try:
        response_data = response.json()
    except ValueError:
        response_data = response.text
    if isinstance(response_data, dict):
        error = response_data.get('error', {})
        message = error.get('message', '') if isinstance(error, dict) else str(error)
    else:
        message = str(response_data)
    message = message.lower()
    return 'reasoning_effort' in message or 'reasoning effort' in message


def _request_completion(endpoint: str, payload: dict, headers: dict):
    url = _completion_url(endpoint)
    request_payload = payload.copy()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = httpx.post(
                url,
                json=request_payload,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
        except httpx.TransportError as e:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = RETRY_BACKOFF * (2 ** (attempt - 1))
            log.warning(f'OpenAI: request attempt={attempt}/{MAX_ATTEMPTS} failed: {e}; retrying in {delay}s')
            time.sleep(delay)
            continue

        if _unsupported_reasoning_effort(response, request_payload):
            if attempt < MAX_ATTEMPTS:
                log.warning('OpenAI: endpoint rejected reasoning_effort; retrying without it')
                request_payload = request_payload.copy()
                request_payload.pop('reasoning_effort')
                continue
        elif response.status_code in (408, 429) or 500 <= response.status_code < 600:
            if attempt < MAX_ATTEMPTS:
                delay = RETRY_BACKOFF * (2 ** (attempt - 1))
                log.warning(f'OpenAI: HTTP {response.status_code} attempt={attempt}/{MAX_ATTEMPTS}; retrying in {delay}s')
                time.sleep(delay)
                continue
        return response
    raise RuntimeError('request attempts exhausted')


def predict(question, image, model_name, system_prompt, prefill, thinking, gen_kwargs):
    del model_name
    t0 = time.perf_counter()
    endpoint = ''
    model = ''
    answer = ''
    response_data = {}
    try:
        endpoint = shared.opts.openai_endpoint
        if not endpoint or not endpoint.strip():
            raise ValueError('endpoint not configured')

        headers = {}
        api_key = shared.opts.openai_api_key
        if api_key and api_key.strip():
            headers['Authorization'] = f'Bearer {api_key.strip()}'

        payload = {
            'messages': [
                {'role': 'system', 'content': system_prompt or shared.opts.caption_vlm_system},
            ],
        }
        model = shared.opts.openai_model
        if model and model.strip():
            payload['model'] = model.strip()

        question = f'{question or ""}{prefill or ""}'
        if image is not None:
            image_data = image.convert('RGB')
            with io.BytesIO() as image_bytes:
                image_data.save(image_bytes, format='JPEG')
                image_url = f'data:image/jpeg;base64,{base64.b64encode(image_bytes.getvalue()).decode("utf-8")}'
            content = [
                {'type': 'image_url', 'image_url': {'url': image_url, 'detail': 'high'}},
                {'type': 'text', 'text': question},
            ]
        else:
            content = question
        payload['messages'].append({'role': 'user', 'content': content})

        gen_kwargs = gen_kwargs or {}
        for key in ('max_output_tokens', 'max_tokens', 'max_new_tokens'):
            if gen_kwargs.get(key) is not None:
                payload['max_tokens'] = gen_kwargs[key]
                break
        if gen_kwargs.get('temperature') is not None:
            payload['temperature'] = gen_kwargs['temperature']
        if gen_kwargs.get('top_p') is not None:
            payload['top_p'] = gen_kwargs['top_p']
        payload['reasoning_effort'] = 'high' if thinking else 'low'

        response = _request_completion(endpoint, payload, headers)
        try:
            response_data = response.json()
        except ValueError as e:
            if response.is_error:
                raise RuntimeError(f'HTTP {response.status_code}: {response.text}') from e
            raise ValueError(f'Invalid JSON response: {e}') from e
        if response.is_error:
            error = response_data.get('error', {}) if isinstance(response_data, dict) else {}
            if isinstance(error, dict):
                error = error.get('message') or error
            raise RuntimeError(f'HTTP {response.status_code}: {error or response.text}')

        answer = response_data['choices'][0]['message']['content']
        if isinstance(answer, list):
            answer = ''.join(item.get('text', '') for item in answer if isinstance(item, dict))
        answer = str(answer or '').strip()
        response_data.pop('choices', {})
    except Exception as e:
        log.error(f'OpenAI: {e}')
        answer = f'Error: {e}'
    provider = endpoint.strip() if endpoint and endpoint.strip() else 'unspecified'
    t1 = time.perf_counter()
    log.debug(f'OpenAI: provider="{provider}" time={t1 - t0:.2f} data={response_data}')
    return answer
