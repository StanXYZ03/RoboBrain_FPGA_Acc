"""Fixed stage/rule diagnostic, with a unique module name for legacy imports."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '2026-10-30-raw-score-fit32-learning'
MODEL_SHA = 'a0b7272f3052a93cba9a1abc0df753fea87e9aa6fb67676106b5b47fe702dd16'
PARAMETER_BYTES = 17751263232
ARMS = ('early_uniform', 'full_vision', 'full', 'late_uniform',
        'late_early_diversity', 'late_final_diversity', 'early_diversity')
EVALUATIONS = tuple(x for x in ARMS if x != 'full_vision')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def operations(records):
    require(len(records) == len({r['sample_id'] for r in records}) == 32, 'Exactly historical32')
    result = []
    for arm in ARMS:
        parts = ('vision', 'language') if arm.startswith('early_') else (('vision',) if arm == 'full_vision' else ('language',))
        result.extend((r['sample_id'], arm, 'forward', part) for r in records for part in parts)
    require(len(result) == 288, 'Exact288/0/0')
    return result


class Budget:
    def __init__(self, path, plan):
        require(len(plan) == 288, 'Fixed288 cap')
        self.plan, self.cursor, self.failed = plan, 0, False
        self.used = dict(forward=0, backward=0, update=0)
        self.stream = Path(path).open('x')

    @contextmanager
    def attempt(self, sid, arm, kind, module):
        require(not self.failed and self.cursor < 288, 'Budget consumed or failed')
        require((sid, arm, kind, module) == tuple(self.plan[self.cursor]) and kind == 'forward', 'Fixed operation order')
        event = dict(index=self.cursor, sample_id=sid, arm=arm, kind=kind, module=module)
        self.cursor += 1
        self.used['forward'] += 1
        append(self.stream, dict(event, status='start', used=dict(self.used)))
        try:
            yield
        except BaseException as error:
            self.failed = True
            append(self.stream, dict(event, status='failed', error=repr(error), used=dict(self.used)))
            raise
        else:
            append(self.stream, dict(event, status='ok', used=dict(self.used)))

    def close(self):
        self.stream.close()
