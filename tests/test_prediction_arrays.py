"""Public output contracts on artificial unit weights; never fit a learner."""
import contextlib,io,json,runpy,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import morphtree
import test_scalable_product as fixtures
from morphtree.prediction_output import prediction_array,probability_array
from morphtree.native_lab_backend import python_backend_scope

class PredictionArrays(unittest.TestCase):
    def model(self,task='binary'):
        m=fixtures.ScalableProduct().model(task)
        m.model_.models[0].base_score=[-.7,.2,.5] if task=='multiclass' else .37
        return m
    def test_classification_shape_dtype_slicing_and_class_order(self):
        for task,classes in [('binary',['GALAXY','STAR']),('multiclass',['GALAXY','QSO','STAR'])]:
            m=self.model(task);m.classes_=classes
            for n in (1,129,17003):
                X=[[1.],[None]]*(n//2)+([[1.]] if n%2 else [])
                pred=m.predict(X);p=m.predict_proba(X)
                self.assertIsInstance(pred,np.ndarray);self.assertEqual(pred.shape,(n,))
                self.assertIsInstance(p,np.ndarray);self.assertEqual(p.shape,(len(X),len(m.classes_)))
                self.assertEqual(p.dtype,np.dtype('float64'))
                self.assertTrue(np.isfinite(p).all());self.assertTrue(((p>=0)&(p<=1)).all())
                np.testing.assert_allclose(p.sum(axis=1),1.,rtol=0,atol=1e-15)
                np.testing.assert_array_equal(pred,np.asarray(classes,dtype=object)[p.argmax(axis=1)])
                self.assertEqual(p[:,1].shape,(n,));self.assertEqual((p[:,1]>.1).dtype,np.dtype('bool'))
    def test_regression_is_numeric_one_dimensional_and_hides_proba(self):
        m=self.model('regression')
        for X in ([[1.]],[[1.],[None]]*9000):
            p=m.predict(X);self.assertIsInstance(p,np.ndarray);self.assertEqual(p.shape,(len(X),));self.assertEqual(p.dtype,np.dtype('float64'))
            np.testing.assert_array_equal(p,np.full(len(X),.37))
        self.assertFalse(hasattr(m,'predict_proba'))
    def test_labels_do_not_lose_large_integer_identity(self):
        for classes in ([0,2**53+1],[-1,2**64-1],[0,2**80],['A','STAR']):
            m=self.model();m.classes_=list(classes)
            self.assertEqual(m.predict([[1.]])[0].item() if hasattr(m.predict([[1.]])[0],'item') else m.predict([[1.]])[0],classes[1])
            self.assertEqual(prediction_array(classes).tolist(),list(classes))
    def test_invalid_probabilities_rejected_without_clipping_or_renormalizing(self):
        for bad in ([[np.nan,.5]],[[np.inf,0.]],[[-.1,1.1]],[[.3,.3]],[[1.]],[[[.5,.5]]]):
            with self.assertRaises(ValueError):probability_array(bad,2,n_samples=1)
        good=[[.1234567890123456,1-.1234567890123456]]
        np.testing.assert_array_equal(probability_array(good,2),np.asarray(good))
    def test_python_and_native_load_paths_are_bitwise_equal(self):
        with tempfile.TemporaryDirectory() as d:
            for task in ('binary','multiclass','regression'):
                m=self.model(task);path=Path(d)/(task+'.json');m.save(path)
                with python_backend_scope():pure=morphtree.load_model(path)
                native=morphtree.load_model(path);X=[[1.],[None]]*257
                np.testing.assert_array_equal(native.predict(X),pure.predict(X))
                if task!='regression':np.testing.assert_array_equal(native.predict_proba(X),pure.predict_proba(X))
                self.assertEqual(native.model_.packet(),pure.model_.packet())
    def test_save_load_variants_and_failed_refit_preserve_output(self):
        from morphtree.scalable import _Scalable
        with tempfile.TemporaryDirectory() as d:
            for task in ('binary','multiclass','regression'):
                m=self.model(task);X=[[1.],[None]];before=m.predict(X);packet=m.model_.packet();history=m.get_mutation_history()
                path=Path(d)/(task+'.json');h=m.save(path);loaded=morphtree.load_model(path,sha256=h)
                np.testing.assert_array_equal(loaded.predict(X),before)
                np.testing.assert_array_equal(loaded._variant_view('selected').predict(X),before)
                with patch.object(_Scalable,'_fit',side_effect=RuntimeError('NO_FIT')),self.assertRaisesRegex(RuntimeError,'NO_FIT'):loaded.fit([],[])
                np.testing.assert_array_equal(loaded.predict(X),before);self.assertEqual(loaded.model_.packet(),packet);self.assertEqual(loaded.get_mutation_history(),history)
    def test_numpy_export_and_stdlib_export_have_explicit_formats(self):
        with tempfile.TemporaryDirectory() as d:
            for task in ('binary','multiclass','regression'):
                m=self.model(task);X=[[1.],[None]]
                p=Path(d)/(task+'-numpy.py');m.export_standalone(p,output_format='numpy');exported=runpy.run_path(str(p))
                self.assertIsInstance(exported['predict'](X),np.ndarray);np.testing.assert_array_equal(exported['predict'](X),m.predict(X))
                if task!='regression':
                    a=exported['predict_proba'](X);self.assertIsInstance(a,np.ndarray);np.testing.assert_array_equal(a,m.predict_proba(X));self.assertEqual(a[:,1].shape,(2,))
                plain=Path(d)/(task+'-python.py');m.export_standalone(plain)
                masked = np.ma.array([[1.], [2.]], mask=[[False], [True]])
                for fn in (m.predict, exported['predict'], runpy.run_path(str(plain))['predict']):
                    with self.assertRaisesRegex(ValueError, 'NumPy masked'):
                        fn(masked)
                    np.testing.assert_array_equal(fn(masked.filled(np.nan)), m.predict(X))
                code='import json,runpy,sys;m=runpy.run_path(sys.argv[1]);v=m["predict"]([[1.],[None]]);assert isinstance(v,list);print(json.dumps(v))'
                child=subprocess.run([sys.executable,'-I','-B','-S','-c',code,str(plain)],capture_output=True,text=True,timeout=10)
                self.assertEqual(child.returncode,0,child.stderr);np.testing.assert_array_equal(json.loads(child.stdout),m.predict(X))
    def test_export_preserves_numpy_column_names_as_plain_literals(self):
        model = self.model()
        names = (np.str_("signal 'Δ'\n"),)
        model.model_.encoder.names = names
        with tempfile.TemporaryDirectory() as directory:
            for fmt in ('python', 'numpy'):
                path = Path(directory) / (fmt + '.py')
                model.export_standalone(path, output_format=fmt)
                namespace = runpy.run_path(str(path))
                exported = namespace['MODEL']['model']['encoder']['names']
                self.assertEqual(exported, list(names))
                self.assertIs(type(exported[0]), str)
                self.assertIs(model.model_.encoder.names, names)

        # StrEnum is an admitted string label, but repr(member) is not
        # a Python literal. Export its value without referring to its class.
        from enum import StrEnum

        class Label(StrEnum):
            A = 'alpha'
            B = 'beta'

        model = self.model()
        model.classes_ = [Label.A, Label.B]
        with tempfile.TemporaryDirectory() as directory:
            for fmt in ('python', 'numpy'):
                path = Path(directory) / (fmt + '.py')
                model.export_standalone(path, output_format=fmt)
                namespace = runpy.run_path(str(path))
                self.assertEqual(namespace['MODEL']['classes'], ['alpha', 'beta'])
                self.assertEqual(list(namespace['predict']([[1.]])), ['beta'])
                self.assertIs(model.classes_[1], Label.B)

    def test_numpy_export_dtype_uses_all_fitted_classes(self):
        cases = [
            ([-1,2**64-1],-1.,-1),
            ([-1,2**64-1],1.,2**64-1),
            ([.5,2],1.,2.),
            (['GALAXY','STAR'],1.,'STAR'),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'predictor.py'
            for classes,score,label in cases:
                with self.subTest(classes=classes,score=score):
                    model = self.model()
                    model.classes_ = classes
                    model.model_.models[0].base_score = score
                    model.export_standalone(path,output_format='numpy')
                    detached = runpy.run_path(str(path))
                    for features in ([[1.]],[[1.],[None],[2.]]):
                        expected = model.predict(features)
                        actual = detached['predict'](features)
                        self.assertEqual(actual.dtype,expected.dtype)
                        self.assertEqual(actual.tolist(),[label]*len(features))
                        self.assertEqual(actual.tolist(),expected.tolist())
                        np.testing.assert_array_equal(detached['predict_proba'](features),model.predict_proba(features))

    def test_sklearn_view_does_not_reintroduce_list_or_truth_value_errors(self):
        for task in ('binary','multiclass','regression'):
            m=self.model(task);X=[[1.],[None]];v=m.as_sklearn()
            np.testing.assert_array_equal(v.predict(X),m.predict(X))
            if task!='regression':np.testing.assert_array_equal(v.predict_proba(X),m.predict_proba(X))
    def test_score_remains_python_float(self):
        for task in ('binary','multiclass','regression'):
            m=self.model(task);y=[.37,.38] if task=='regression' else [0,1]
            self.assertIs(type(m.score([[1.],[None]],y)),float)
            masked = np.ma.array(y, mask=[True, False])
            for fn in (m.score, m.evaluate):
                with self.assertRaisesRegex(ValueError, 'NumPy masked'):
                    fn([[1.], [None]], masked)
        m=self.model();m.classes_=['A','STAR']
        self.assertIs(type(m.score([[1.],[None]],['A','STAR'])),float)

    def test_regression_score_handles_representable_ratio_with_extreme_targets(self):
        model = self.model('regression')
        model.model_.models[0].base_score = 0.
        X = [[-1.], [0.], [1.]]
        limit = sys.float_info.max
        self.assertEqual(model.score(X, [-limit, limit, limit]), -.125)
        model.model_.models[0].base_score = limit
        self.assertEqual(model.score(X, [-limit, -limit, -limit]), 0.)
        model.model_.models[0].base_score = 0.
        tiny = np.nextafter(0., 1.).item()
        self.assertEqual(model.score(X[:2], [0., tiny]), -1.)

        # A half-ulp mean is not representable: SSE = 1, SST = 1/2.
        for origin in (2.**52, -(2.**52)):
            model.model_.models[0].base_score = origin
            y = [origin, origin + (1. if origin > 0 else -1.)]
            self.assertEqual(model.score(X[:2], y), -1.)
            self.assertEqual(model.evaluate(X[:2], y)['metrics']['R2'], -1.)
            self.assertEqual(model.score(X[:2], y[::-1]), -1.)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows path syntax')
    def test_cli_loads_long_local_feature_path(self):
        from morphtree import cli
        from morphtree.artifact_paths import local_artifact_path

        with tempfile.TemporaryDirectory() as name, python_backend_scope():
            root = Path(name)
            saved = root / 'model.json'
            self.model('regression').save(saved)
            ordinary = root / ('a' * 140) / ('b' * 140) / 'features.json'
            extended = local_artifact_path(ordinary)
            self.assertGreaterEqual(len(str(ordinary)), 260)
            extended.parent.mkdir(parents=True)
            try:
                extended.write_text('[[1.0], [2.0]]', encoding='utf-16')
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    status = cli.main(['predict', '--model', str(saved), '--input', str(ordinary)])
                self.assertEqual(status, 0)
                self.assertEqual(json.loads(stdout.getvalue()), {'prediction': [.37, .37]})
            finally:
                extended.unlink(missing_ok=True)
                extended.parent.rmdir()
                extended.parent.parent.rmdir()

    def test_cli_validates_the_entire_named_json_table_before_prediction(self):
        from morphtree import cli
        from morphtree.data import validate_X

        rejected = [{"columns": ["left", "right"], "rows": [row]}
                    for row in ([1], [1, 2, 3], '12', {'left': 1, 'right': 2})]
        rejected.extend(({"columns": ["left", "left"], "rows": [[1, 2]]},
                         {"columns": {"left": 1}, "rows": [[1]]},
                         {"columns": ["left"], "rows": {"row": [1]}}))
        with tempfile.TemporaryDirectory() as name, patch.object(cli, 'load_model'):
            path = Path(name) / 'rows.json'
            args = ['predict', '--model', 'fixture.json', '--input', str(path)]
            for document in rejected:
                with self.subTest(document=document):
                    path.write_text(json.dumps(document), encoding='utf8')
                    stderr = io.StringIO()
                    with (patch.object(cli, '_predict_document') as predict, contextlib.redirect_stderr(stderr),
                          self.assertRaises(SystemExit) as stopped):
                        cli.main(args)
                    predict.assert_not_called()
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertIn('ValueError:', stderr.getvalue())

            def prediction(model, table):
                return {'prediction': validate_X(table, 2, ['left', 'right'])}

            path.write_text(json.dumps({'columns': ['right', 'left'], 'rows': [[2, 1], [4, 3]]}),
                            encoding='utf8')
            stdout = io.StringIO()
            with patch.object(cli, '_predict_document', prediction), contextlib.redirect_stdout(stdout):
                self.assertEqual(cli.main(args), 0)
            self.assertEqual(json.loads(stdout.getvalue()), {'prediction': [[1.0, 2.0], [3.0, 4.0]]})


    def test_cli_accepts_positional_json_in_supported_unicode_encodings(self):
        from morphtree import cli
        from morphtree.persistence import decode_json_bytes

        rows = [[1.0, None], [2.0, 3.0]]
        with tempfile.TemporaryDirectory() as name, patch.object(cli, 'load_model'):
            path = Path(name) / 'rows.json'
            args = ['predict', '--model', 'fixture.json', '--input', str(path)]
            for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'utf-32'):
                with self.subTest(encoding=encoding):
                    raw = json.dumps(rows).encode(encoding)
                    path.write_bytes(raw)
                    stdout = io.StringIO()
                    with self.assertRaisesRegex(ValueError, 'JSON object'):
                        decode_json_bytes(raw)
                    with (patch.object(cli, '_predict_document', return_value={'prediction': [1, 2]}) as predict,
                          contextlib.redirect_stdout(stdout)):
                        self.assertEqual(cli.main(args), 0)
                    self.assertEqual(predict.call_args.args[1], rows)
                    self.assertEqual(json.loads(stdout.getvalue()), {'prediction': [1, 2]})


if __name__=='__main__':unittest.main()
