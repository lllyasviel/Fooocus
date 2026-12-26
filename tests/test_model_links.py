import hashlib
import http.server
import json
import os
import struct
import tempfile
import threading
import types
import unittest
from unittest import mock

from modules import model_links
from modules.model_links import CHECKPOINT, LORA, LinkError

SDXL = {'conditioner.embedders.1.model.x': {}, 'model.diffusion_model.input_blocks.0': {}}
SD15 = {'cond_stage_model.x': {}, 'model.diffusion_model.input_blocks.0': {}}
SDXL_LORA = {'lora_unet_input_blocks_7_1_transformer_blocks_9_attn1.lora_down.weight': {}}
SD15_LORA = {'lora_unet_down_blocks_0_attentions_0.lora_down.weight': {}, '__metadata__': {'ss_base_model_version': 'sd_v1'}}


def safetensors(header, body=b'weights' * 50):
    text = json.dumps(header).encode()
    return struct.pack('<Q', len(text)) + text + body


class Server(http.server.BaseHTTPRequestHandler):
    files, seen, ranges = {}, [], True

    def do_GET(self):
        self.seen.append((self.path, self.headers.get('Range'), self.headers.get('Authorization')))
        data = self.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        wanted = self.headers.get('Range') if self.ranges else None
        if wanted:
            start, end = (int(x) for x in wanted[6:].split('-'))
            data = data[start:end + 1]
        self.send_response(206 if wanted else 200)
        self.send_header('Content-Length', str(len(data) + (1000 if 'short' in self.path else 0)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class TestDownloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Server)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
        Server.files = {'/model': safetensors(SDXL), '/lora': safetensors(SDXL_LORA), '/old': safetensors(SD15), '/page': b'<html>' * 50,
                        '/short': b'half', '/empty': b'', '/huge': struct.pack('<Q', 2 ** 60) + b'{}', '/list': safetensors([1])}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, Server.seen, Server.ranges = folder.name, [], True

    def test_a_file_arrives_complete(self):
        target, data = os.path.join(self.folder, 'new', 'x.bin'), Server.files['/model']
        model_links.download(f'{self.url}/model', target, sha256=hashlib.sha256(data).hexdigest().upper())
        with open(target, 'rb') as file:
            self.assertEqual(file.read(), data)
        self.assertEqual(os.listdir(os.path.dirname(target)), ['x.bin'])

    def test_a_broken_download_leaves_nothing_behind(self):
        for path, check in (('/short', None), ('/missing', None), ('/model', '0' * 64)):
            with self.assertRaises(LinkError, msg=path):
                model_links.download(self.url + path, os.path.join(self.folder, 'x.bin'), sha256=check)
            self.assertEqual(os.listdir(self.folder), [], path)
        with self.assertRaises(LinkError):
            model_links.download('http://127.0.0.1:1/x', os.path.join(self.folder, 'x.bin'))

    def test_a_full_disk_is_noticed_before_the_download(self):
        with mock.patch('shutil.disk_usage', return_value=types.SimpleNamespace(free=10)), self.assertRaisesRegex(LinkError, 'disk space'):
            model_links.download(f'{self.url}/model', os.path.join(self.folder, 'x.bin'))
        self.assertEqual(os.listdir(self.folder), [])

    def test_only_the_beginning_is_read_to_find_out_what_a_file_is(self):
        for ranges in (True, False):  # some servers ignore the wish for a part
            Server.ranges = ranges
            self.assertEqual(model_links._read_header(f'{self.url}/model'), SDXL)
        self.assertTrue(all(wanted for _, wanted, _ in Server.seen))

    def test_other_files_are_refused(self):
        for path in ('/page', '/empty', '/huge', '/list', '/short'):
            with self.assertRaises(LinkError, msg=path):
                model_links._read_header(self.url + path)

    def test_kind_of_file(self):
        self.assertEqual((model_links.model_kind(SDXL), model_links.model_kind(SDXL_LORA)), (CHECKPOINT, LORA))
        self.assertEqual(model_links.model_kind({'lora_te2_x.lora_up.weight': {}}), LORA)
        for wrong in (SD15, SD15_LORA, {}, {'__metadata__': None}, {'double_blocks.0': {}}):
            with self.assertRaises(LinkError, msg=wrong):
                model_links.model_kind(wrong)

    def test_a_model_that_is_already_there_is_not_downloaded_again(self):
        found = dict(url=f'{self.url}/lora', file='x.safetensors', kind=LORA, headers=None, sha256=None)
        for _ in range(2):
            self.assertEqual(model_links.install(found, os.path.join(self.folder, 'c'), os.path.join(self.folder, 'l')), 'x.safetensors')
        self.assertEqual((len(Server.seen), os.listdir(self.folder)), (1, ['l']))


class TestLinks(unittest.TestCase):
    def look_up(self, link, answers=None, key=''):
        self.asked = []

        def get(url, **options):
            self.asked.append(url)
            return types.SimpleNamespace(json=lambda: next(value for part, value in (answers or {}).items() if part in url))

        with mock.patch.object(model_links, '_get', get), mock.patch.object(model_links, '_read_header', lambda url, headers: SDXL):
            return model_links.look_up(link, key)

    def test_hugging_face(self):
        found = self.look_up(' https://huggingface.co/some/repo/blob/main/sub/My%20Model.safetensors?download=true ')
        self.assertEqual((found['url'], found['file'], found['kind']),
                         ('https://huggingface.co/some/repo/resolve/main/sub/My%20Model.safetensors', 'My Model.safetensors', CHECKPOINT))
        one = {'api/models': {'siblings': [{'rfilename': 'a.safetensors'}, {'rfilename': 'unet/b.safetensors'}, {'rfilename': 'a.ckpt'}]}}
        self.assertEqual(self.look_up('huggingface.co/some/repo', one)['file'], 'a.safetensors')
        for listing in ([], [{'rfilename': 'a.safetensors'}, {'rfilename': 'b.safetensors'}]):
            with self.assertRaises(LinkError):
                self.look_up('https://huggingface.co/some/repo', {'api/models': {'siblings': listing}})

    def test_civitai(self):
        files = [{'name': 'x.yaml', 'type': 'Config'}, {'name': 'small.safetensors', 'type': 'Pruned Model'},
                 {'name': 'big.safetensors', 'type': 'Model', 'primary': True, 'hashes': {'SHA256': 'AB'}}]
        answers = {'model-versions/22': {'files': files}, 'v1/models/11': {'modelVersions': [{'id': 22}, {'id': 21}]}}
        for link in ('https://civitai.com/models/11/some-name', 'https://civitai.com/models/11?modelVersionId=22', 'https://civitai.com/api/download/models/22'):
            found = self.look_up(link, answers, ' my-key ')
            self.assertEqual((found['url'], found['file'], found['sha256']), ('https://civitai.com/api/download/models/22', 'big.safetensors', 'AB'))
            self.assertEqual(found['headers'], {'Authorization': 'Bearer my-key'})
            self.assertNotIn('my-key', ''.join(self.asked) + found['url'])  # keys never go into an address

    def test_everything_else_is_refused_without_contact(self):
        for link in ('', None, 'cat', 'https://example.com/a.safetensors', 'https://huggingface.co.evil.com/a/b', 'https://evil.com/huggingface.co/a/b',
                     'https://huggingface.co@evil.com/a/b', 'file:///etc/passwd', 'http://127.0.0.1/a/b', 'https://huggingface.co/datasets/a/b',
                     'https://huggingface.co/a/b/resolve/main/../../x.safetensors', 'https://civitai.com/user/x', 'https://civitai.com/models/abc',
                     'https://huggingface.co/a/b/blob/main/x.ckpt', 'https://huggingface.co/a/b/blob/main/.safetensors'):
            with self.assertRaises(LinkError, msg=link):
                self.look_up(link)
            self.assertEqual(self.asked, [], link)

    def test_file_names_cannot_leave_the_folder(self):
        for name, safe in (('../../x.safetensors', 'x.safetensors'), ('..\\..\\x.safetensors', 'x.safetensors'), ('a:b*c.safetensors', 'a_b_c.safetensors')):
            self.assertEqual(model_links._safe_name(name), safe)


if __name__ == '__main__':
    unittest.main()
