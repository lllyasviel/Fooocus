"""Downloads: models and LoRAs from a pasted Hugging Face or Civitai link, and small files the Studio needs.

Only SDXL models in the safetensors format are accepted: Fooocus cannot run others, and older formats can contain programs.
"""
import hashlib
import json
import os
import re
import shutil
import struct
import urllib.parse

import requests

CHECKPOINT = 'model'
LORA = 'lora'
TIMEOUT = (10, 60)  # seconds to connect, seconds without any data
HEADER_LIMIT = 32 * 1024 * 1024
_SAFE_NAME = re.compile(r'[^\w.\- ]+')


class LinkError(ValueError):
    """A problem with a download. The message is shown in the UI."""


def _get(url: str, **options) -> requests.Response:
    try:
        response = requests.get(url, timeout=TIMEOUT, **options)
    except requests.RequestException as e:
        raise LinkError(f'Could not reach {urllib.parse.urlsplit(url).hostname}: {type(e).__name__}.')
    if response.status_code in (401, 403):
        raise LinkError('This file needs an account. For Civitai, add your own Civitai key below the link and try again.')
    if response.status_code == 404:
        raise LinkError('Nothing was found at this link.')
    if not response.ok:
        raise LinkError(f'The website answered with error {response.status_code}. Try again later.')
    return response


def download(url: str, target: str, headers: dict | None = None, sha256: str | None = None, progress=None) -> str:
    """Saves a file. It only gets its real name when it is complete, so a broken download is never used."""
    part = target + '.part'
    os.makedirs(os.path.dirname(target), exist_ok=True)
    digest, done = hashlib.sha256(), 0
    try:
        with _get(url, headers=headers, stream=True) as response, open(part, 'wb') as file:
            total = int(response.headers.get('Content-Length') or 0)
            if total and shutil.disk_usage(os.path.dirname(target)).free < total + 500 * 1024 ** 2:
                raise LinkError(f'Not enough free disk space for {total / 1024 ** 3:.1f} GB.')
            for block in response.iter_content(1024 * 1024):
                file.write(block)
                digest.update(block)
                done += len(block)
                if progress is not None and total:
                    progress(done / total, desc=f'Downloading {done / 1024 ** 3:.2f} of {total / 1024 ** 3:.2f} GB')
        if total and done != total and not response.headers.get('Content-Encoding'):
            raise LinkError('The download stopped early. Try again.')
        if sha256 and digest.hexdigest() != sha256.lower():
            raise LinkError('The downloaded file is damaged. Try again.')
        os.replace(part, target)
    except requests.RequestException as e:
        raise LinkError(f'The download stopped: {type(e).__name__}. Try again.')
    finally:
        if os.path.exists(part):
            os.remove(part)
    return target


def model_kind(header: dict) -> str:
    """Looks at the names inside a safetensors file. Raises LinkError when Fooocus cannot use the file."""
    names = [name for name in header if name != '__metadata__']
    has = lambda *parts: any(part in name for name in names for part in parts)
    if any(name.startswith(('lora_unet_', 'lora_te', 'unet.', 'transformer.')) and 'lora' in name for name in names):
        base = str((header.get('__metadata__') or {}).get('ss_base_model_version', ''))
        # only SDXL has a second text encoder and ten layers in its large attention blocks
        if base.startswith('sdxl') or has('lora_te2_', 'transformer_blocks_9_', 'transformer_blocks.9.'):
            return LORA
        raise LinkError('This LoRA is not for SDXL, so Fooocus cannot use it.')
    if has('conditioner.embedders.1.') and has('model.diffusion_model.'):
        return CHECKPOINT
    if has('model.diffusion_model.', 'cond_stage_model.', 'double_blocks.'):
        raise LinkError('This model is not an SDXL model, so Fooocus cannot use it.')
    raise LinkError('This file is not a complete SDXL model or a LoRA.')


def _read_header(url: str, headers: dict | None = None) -> dict:
    """Reads only the table of contents, so an unsuitable file is refused before gigabytes are downloaded."""
    def part(start, end):
        with _get(url, headers=(headers or {}) | {'Range': f'bytes={start}-{end}'}, stream=True) as response:
            data = b''
            try:
                for block in response.iter_content(65536):
                    data += block
                    if len(data) > end:  # a server that ignores the range sends everything
                        break
            except requests.RequestException as e:
                raise LinkError(f'The connection was lost: {type(e).__name__}. Try again.')
            return data[start:end + 1] if response.status_code == 200 else data[:end - start + 1]

    size = part(0, 7)
    length = struct.unpack('<Q', size)[0] if len(size) == 8 else 0
    if not 2 <= length <= HEADER_LIMIT:
        raise LinkError('This is not a safetensors file.')
    try:
        header = json.loads(part(8, 7 + length))
    except ValueError:
        raise LinkError('This is not a safetensors file.')
    if not isinstance(header, dict):
        raise LinkError('This is not a safetensors file.')
    return header


def _safe_name(name: str) -> str:
    name = _SAFE_NAME.sub('_', os.path.basename(name.replace('\\', '/'))).strip(' .')
    if not name.lower().endswith('.safetensors') or len(name) < 13:
        raise LinkError('Only files that end in .safetensors can be used.')
    return name[:-12][:100] + '.safetensors'


def _hugging_face(path: list[str]) -> dict:
    if len(path) < 2 or path[0] in ('datasets', 'spaces', 'docs', 'blog'):
        raise LinkError('Open the model on Hugging Face and copy its link.')
    repo = '/'.join(path[:2])
    if len(path) > 4 and path[2] in ('blob', 'resolve'):
        revision, file = path[3], '/'.join(path[4:])
    else:
        listing = _get(f'https://huggingface.co/api/models/{urllib.parse.quote(repo)}').json()
        files = [x['rfilename'] for x in listing.get('siblings', []) if x['rfilename'].endswith('.safetensors') and '/' not in x['rfilename']]
        if len(files) != 1:
            raise LinkError('This page has no single model file. Open "Files", click the .safetensors file you want and copy that link.'
                            if not files else f'This page has {len(files)} models. Click the one you want under "Files" and copy that link.')
        revision, file = 'main', files[0]
    return dict(url=f'https://huggingface.co/{urllib.parse.quote(repo)}/resolve/{urllib.parse.quote(revision)}/{urllib.parse.quote(file)}',
                file=_safe_name(file), headers=None, sha256=None)


def _civitai(path: list[str], query: dict, key: str) -> dict:
    api = 'https://civitai.com/api/v1/'
    if path[:3] == ['api', 'download', 'models'] and len(path) > 3 and path[3].isdigit():
        version = path[3]
    elif path[:1] == ['models'] and len(path) > 1 and path[1].isdigit():
        version = query.get('modelVersionId', [''])[0]
        if not version.isdigit():
            versions = _get(f'{api}models/{path[1]}').json().get('modelVersions') or []
            if not versions:
                raise LinkError('This Civitai page has no file to download.')
            version = str(versions[0]['id'])
    else:
        raise LinkError('Open the model on Civitai and copy the link from the address bar.')
    details = _get(f'{api}model-versions/{version}').json()
    files = [x for x in details.get('files') or [] if str(x.get('name', '')).lower().endswith('.safetensors') and x.get('type') in ('Model', 'Pruned Model')]
    if not files:
        raise LinkError('This Civitai model has no safetensors file.')
    file = next((x for x in files if x.get('primary')), files[0])
    return dict(url=f'https://civitai.com/api/download/models/{version}', file=_safe_name(file['name']),
                headers={'Authorization': f'Bearer {key}'} if key else None, sha256=(file.get('hashes') or {}).get('SHA256'))


def look_up(link: str | None, key: str | None = '') -> dict:
    """Finds the file behind a link: its address, name and kind. Downloads nothing large."""
    link = (link or '').strip()
    parts = urllib.parse.urlsplit(link if '://' in link else f'https://{link}')
    host = (parts.hostname or '').removeprefix('www.')
    path = [urllib.parse.unquote(x) for x in parts.path.split('/') if x]
    if any(x in ('.', '..') for x in path):
        raise LinkError('This link is not valid.')
    if not link:
        raise LinkError('Paste a link first.')
    if host in ('huggingface.co', 'hf.co'):
        found = _hugging_face(path)
    elif host == 'civitai.com':
        found = _civitai(path, urllib.parse.parse_qs(parts.query), (key or '').strip())
    else:
        raise LinkError('Only links from huggingface.co and civitai.com work here.')
    found['kind'] = model_kind(_read_header(found['url'], found['headers']))
    return found | {'link': link}


def install(found: dict, checkpoints: str, loras: str, progress=None) -> str:
    """Downloads the file into the right folder, or uses it when it is already there. Returns its name."""
    target = os.path.join(checkpoints if found['kind'] == CHECKPOINT else loras, found['file'])
    if not os.path.exists(target):
        download(found['url'], target, found['headers'], found['sha256'], progress)
    return found['file']
