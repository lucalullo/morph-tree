"""Inspect, predict and export saved public MorphTree models (no training)."""
import argparse,json
import sys
from types import SimpleNamespace
from . import load_model
from .artifact_paths import local_artifact_path
from .data import validate_names
from .persistence import regular_file_size,read_regular_bytes,decode_json_bytes,LoadLimits


class _NamedRows:
    """JSON rows with column names for both supported model generations."""
    def __init__(self, rows, names, check):
        if type(names) is not list or not names:
            raise ValueError('Named JSON input requires a nonempty columns array')
        validate_names(names, len(names))
        if type(rows) is not list:
            raise ValueError('Named JSON input requires a rows array')
        for index, row in enumerate(rows):
            if index % 4096 == 0:
                check()
            if type(row) is not list or len(row) != len(names):
                raise ValueError(f'JSON row {index + 1} must be an array with {len(names)} columns')
        self.rows = rows
        self.columns = tuple(names)
        self.shape = len(rows), len(names)
    def __len__(self):return len(self.rows)
    def to_numpy(self):return self.rows
    def itertuples(self,index=False,name=None):return iter(self.rows)
    @property
    def iloc(self):return self
    @property
    def loc(self):return self

    def __getitem__(self,key):
        rows, columns = key
        indices = range(*rows.indices(len(self.rows)))
        if isinstance(columns, int):
            return SimpleNamespace(array=(self.rows[i][columns] for i in indices))
        # The historical decoder requests column names via .loc before reading rows.
        by_name = {name: index for index, name in enumerate(self.columns)}
        positions = [by_name[name] for name in columns]
        return ([self.rows[i][j] for j in positions] for i in indices)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('inspect','predict','export'))
    p.add_argument('--model',required=True);p.add_argument('--sha256')
    p.add_argument('--input');p.add_argument('--output')
    a=p.parse_args(argv)
    try:
        m=load_model(a.model,sha256=a.sha256)
        if a.command=='inspect':v={'program':m.get_algorithm_program(),'recipe':m.get_recipe(),'history':m.get_mutation_history()}
        elif a.command=='export':
            if not a.output:raise ValueError('--output required')
            m.export_standalone(a.output);v={'standalone':a.output,'new_fits':0}
        else:
            if not a.input:raise ValueError('--input required')
            f=local_artifact_path(a.input)
            from .scalable import managed_resources
            from .resource_plan import io_seconds
            size=regular_file_size(f);res=managed_resources('auto',io_seconds(size))
            if size<1:raise ValueError('Nonempty regular JSON input required')
            res.reserve(size*12+4096,'CLI JSON input workspace')
            limits = LoadLimits(max_bytes=max(1, res.bytes_limit // 12))
            raw = read_regular_bytes(f, limits.max_bytes)
            v = decode_json_bytes(raw, limits, reserve=res.reserve, allow_array=True)
            x=_NamedRows(v['rows'],v['columns'],res.check) if type(v) is dict and set(v)=={'columns','rows'} else v
            prediction=_predict_document(m,x)
            del raw, v, x
            _write_prediction(prediction, sys.stdout)
            return 0
        print(json.dumps(v,ensure_ascii=False,allow_nan=False));return 0
    except (ValueError,TypeError,OSError,RuntimeError,ImportError,MemoryError) as e:p.exit(2,type(e).__name__+': '+str(e)+'\n')


def _predict_document(model, rows):
    if model.task_ == 'regression':
        return {'prediction': model.predict(rows)}

    from .scalable import _Scalable
    if isinstance(model, _Scalable) and not hasattr(model, '_historical_model'):
        from .prediction_output import prediction_array

        probabilities = model.predict_proba(rows)
        labels = prediction_array(model.classes_)
        if model.task_ == 'binary':
            # Keep the public binary decision at exactly 0.5.
            choices = (probabilities[:, 1] >= .5).astype(int)
        else:
            choices = probabilities.argmax(axis=1)
        return {
            'prediction': labels[choices],
            'probabilities': probabilities,
        }

    # Historical artifacts delegate to their original prediction rules.
    return {
        'prediction': model.predict(rows),
        'probabilities': model.predict_proba(rows),
    }


def _write_prediction(document, stream):
    """Serialize validated predictions without a result-sized Python list or string."""
    stream.write('{')
    for index, (key, values) in enumerate(document.items()):
        if index:
            stream.write(', ')
        stream.write(json.dumps(key) + ': [')
        # Bound conversions by cell count, including wide multiclass outputs.
        width = values.shape[1] if getattr(values, 'ndim', 1) == 2 else 1
        batch = max(1, 4096 // max(1, width))
        for start in range(0, len(values), batch):
            block = values[start:start + batch]
            if hasattr(block, 'tolist'):
                block = block.tolist()
            if start:
                stream.write(', ')
            encoded = json.dumps(block, ensure_ascii=False, allow_nan=False)
            stream.write(encoded[1:-1])
        stream.write(']')
    stream.write('}\n')


if __name__=='__main__':raise SystemExit(main())
