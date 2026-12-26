"""Runs work one after another on the server.

The page only watches. So more work can be added while images are being made, and a run survives a page that is
reloaded or a phone that goes to sleep.
"""
import html
import itertools
import threading
import time
import traceback
import types

from modules.studio import StudioError

MAX_WAITING = 30


class Batch:
    """The work from one click: one or more worker tasks, and what to do with their pictures afterwards."""
    _numbers = itertools.count(1)

    def __init__(self, title: str, tasks: list, source=None, finish=None):
        self.id = next(self._numbers)
        self.title = title
        self.tasks = tasks
        self.source = source  # input image for the before/after comparison
        self.finish = finish  # gets [(task, paths), …], returns more (path, caption) pairs to show first
        self.stopped = False


class StudioQueue:
    def __init__(self, submit, interrupt=lambda: None, reset=lambda: None, sort=lambda paths, task: paths):
        self._submit, self._interrupt, self._reset, self._sort = submit, interrupt, reset, sort
        self._lock = threading.RLock()
        self.waiting: list[Batch] = []
        self.active = False
        self.version = 0  # goes up with every change, so the page knows when to redraw
        self.number, self.finished_at = 0, 0.0  # which run this is, and when it ended
        self._clear()

    def _clear(self):
        self.running, self.task = None, None
        self.position = (0, 0)
        self.progress, self.preview = (1, 'Waiting for task to start ...'), None
        self.done, self.current = [], []  # (path, caption) pairs: finished tasks, and the task that is running
        self.sources, self.files, self.problems = {}, [], []

    def add(self, batch: Batch) -> bool:
        """Returns True when this started a new run, False when the batch waits behind another one."""
        with self._lock:
            if len(self.waiting) >= MAX_WAITING:
                raise StudioError(f'The queue is full. It holds {MAX_WAITING} waiting items.')
            self.waiting.append(batch)
            self.version += 1
            if self.active:
                return False
            self._clear()
            self.active = True
            self.number += 1
            threading.Thread(target=self._work, daemon=True).start()
            return True

    def change(self, command: str):
        """Commands from the list on the page: up:3, down:3, remove:3 or clear:0."""
        action, _, number = (command or '').partition(':')
        with self._lock:
            if action == 'clear':
                self.waiting.clear()
            at = next((i for i, batch in enumerate(self.waiting) if str(batch.id) == number.split(':')[0]), None)
            if at is not None:
                batch = self.waiting.pop(at)
                if action != 'remove':
                    self.waiting.insert(max(0, at + {'up': -1, 'down': 1}.get(action, 0)), batch)
            self.version += 1

    def stop(self):
        """Ends the batch that is running. Waiting batches stay in line."""
        with self._lock:
            if self.running is None:
                return
            self.running.stopped = True
            if self.task is not None:
                self.task.last_stop = 'stop'
                if self.task.processing:
                    self._interrupt()

    def skip(self):
        with self._lock:
            if self.task is not None:
                self.task.last_stop = 'skip'
                if self.task.processing:
                    self._interrupt()

    def shots(self) -> list[tuple]:
        with self._lock:
            return self.done + self.current

    def state(self) -> types.SimpleNamespace:
        """Everything the page shows, taken at one moment."""
        with self._lock:
            return types.SimpleNamespace(active=self.active, version=self.version, number=self.number, position=self.position, progress=self.progress,
                                         preview=self.preview, shots=self.done + self.current, sources=dict(self.sources), files=list(self.files),
                                         problems=list(self.problems), title=self.running.title if self.running else '')

    def _set(self, **values):
        with self._lock:
            for name, value in values.items():
                setattr(self, name, value)
            self.version += 1

    def _work(self):
        while True:
            with self._lock:
                if not self.waiting:
                    self.running, self.task, self.active, self.finished_at = None, None, False, time.time()
                    self.version += 1
                    return
                self._set(running=self.waiting.pop(0), preview=None, progress=(1, 'Waiting for task to start ...'))
            try:
                self._run(self.running)
            except Exception as e:
                traceback.print_exc()
                self._set(problems=self.problems + [f'{self.running.title}: {e}'])

    def _run(self, batch: Batch):
        self._reset()
        results = []
        for number, task in enumerate(batch.tasks, start=1):
            with self._lock:
                if batch.stopped:
                    break
                self._set(task=task, position=(number, len(batch.tasks)), current=[])
            if task.prepare is not None:
                task.prepare(task, [path for _, paths in results for path in paths])
            self._submit(task)
            finished = False
            while not finished:
                if not task.yields:
                    time.sleep(0.01)
                    continue
                flag, product = task.yields.pop(0)
                if flag == 'preview':
                    percentage, title, image = product
                    self._set(progress=(percentage, title), preview=self.preview if image is None else image)
                elif flag == 'results':
                    self._set(current=[(x, task.label) for x in product])
                elif flag == 'finish':
                    paths = list(self._sort(product, task))
                    results.append((task, [x for x in paths if isinstance(x, str)]))
                    if batch.source is not None:
                        self.sources |= {x: batch.source for x in paths if isinstance(x, str)}
                    self._set(done=self.done + [(x, task.label) for x in paths], current=[])
                    finished = True
        if batch.finish is not None and (any(paths for _, paths in results) or not batch.tasks):
            self._set(progress=(99, 'Putting everything together ...'))
            before = len(self.done) - sum(len(paths) for _, paths in results)
            extra = [x for x in batch.finish(results) or []]
            self.files += [path for path, _ in extra if not path.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
            extra = [x for x in extra if x[0] not in self.files]
            if batch.source is not None:
                self.sources |= {path: batch.source for path, _ in extra}
            self._set(done=self.done[:before] + extra + self.done[before:])

    def html(self) -> str:
        """The list of waiting work, with buttons to reorder or remove it."""
        with self._lock:
            waiting = list(self.waiting)
        if not waiting:
            return ''
        button = lambda action, number, text, enabled=True: (
            f'<button type="button" class="{action}" onclick="studio_send(\'queue_command\', \'{action}:{number}\')" '
            f'aria-label="{text}" title="{text}"{"" if enabled else " disabled"}></button>')
        rows = ''.join(
            f'<li><span>{html.escape(batch.title)}</span><i>{len(batch.tasks) or 1} {"runs" if len(batch.tasks) > 1 else "run"}</i>'
            + button('up', batch.id, 'Move up', i > 0) + button('down', batch.id, 'Move down', i < len(waiting) - 1)
            + button('remove', batch.id, 'Remove') + '</li>' for i, batch in enumerate(waiting))
        return (f'<div class="waiting"><p>Next in the queue<button type="button" class="link" '
                f'onclick="studio_send(\'queue_command\', \'clear:0\')">Remove all</button></p><ol>{rows}</ol></div>')
