"""Read-only professional presentations on artificial weights; zero trainer fits."""
import copy
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import morphtree
import test_scalable_product as fixtures
from morphtree.product_quality import MutationHistory, SaveResult, emit_fit_progress, table
from morphtree.scalable_receipts import Ledger


class ProductDisplay(unittest.TestCase):
    def test_notebook_display_preserves_machine_fields_and_can_be_disabled(self):
        model=fixtures.ScalableProduct().model()
        before=model.report();summary=model.summary()
        rendered=model._repr_html_()
        for label in ('Model status and configuration','Performance','Independent TEST','Evolution','Computational resources'):
            self.assertIn(label,rendered)
        self.assertIn('<details',rendered)
        self.assertEqual(model.report(),before);self.assertEqual(model.summary(),summary)
        self.assertIs(model.set_html_display(False),model);self.assertIsNone(model._repr_html_())
        with self.assertRaises(TypeError):model.set_html_display(1)
        model.set_html_display(True);self.assertIn('MorphTreeClassifier',repr(model))
        self.assertIn('State',morphtree.MorphTreeRegressor()._repr_html_())

    def test_report_escaping_and_mutation_history_compatibility(self):
        content='<script>alert(1)</script>'
        rendered=table(content,{'feature':content,'detail':{'name':content}})
        self.assertNotIn('<script>',rendered);self.assertIn('&lt;script&gt;',rendered)
        rows=[dict(generation=0,operator='growth_policy',decision='ROLLBACK')]
        history=MutationHistory(copy.deepcopy(rows));self.assertEqual(list(history),rows)
        self.assertIn('internal SEARCH only',repr(history));self.assertIn('Rolled back',history._repr_html_())
        self.assertIn('Attempt 1', repr(history))
        self.assertIn('Mutation 1', history._repr_html_())
        self.assertEqual(list(history),rows)
        trained = dict(rows[0], event='MUTATION_AUDIT', decision='NO_OP', child_model_sha256='1'*64)
        self.assertIn('Child trained', MutationHistory([trained])._repr_html_())

    def test_single_save_result_matches_default_exact_bytes(self):
        with tempfile.TemporaryDirectory() as work:
            for task in ('regression','binary','multiclass'):
                with self.subTest(task=task):
                    model=fixtures.ScalableProduct().model(task);old=Path(work)/'old.json';new=Path(work)/'new.json'
                    default=model.save(old);result=model.save(new,return_format='result')
                    self.assertIs(type(default),str);self.assertIsInstance(result,SaveResult)
                    self.assertEqual(old.read_bytes(),new.read_bytes());raw=new.read_bytes()
                    self.assertEqual(result.sha256,default);self.assertEqual(result.sha256,hashlib.sha256(raw).hexdigest())
                    self.assertEqual(result.size_bytes,len(raw));self.assertEqual(result.selected_variant,'selected')
                    self.assertEqual(result.serialized_variants,('selected',));self.assertEqual(result.path,str(new.absolute()))
                    self.assertEqual(result.status,'WRITTEN');self.assertIn('MorphTree saved model',result._repr_html_())
            invalid=Path(work)/'invalid.json'
            with self.assertRaises(ValueError):model.save(invalid,return_format='other')
            self.assertFalse(invalid.exists())

    def test_variant_bundle_result_records_saved_variants_without_new_training(self):
        model=fixtures.ScalableProduct().model();model._research_structural_before_numeric=model.model_
        # A partial artificial receipt origin suffices for the existing save
        # contract; never label this fixture a completed fit.
        model.report_['events']=[Ledger().emit('CALL_STARTED',dict(engine_sha256='0'*64,scope='PRIVATE_QUALITY019_NOT_PUBLISHED',requested_task='classification'))]
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/'bundle.json';default=model.save(path);before=path.read_bytes()
            result=model.save(path,return_format='result')
            self.assertEqual(path.read_bytes(),before);self.assertEqual(result.sha256,default)
            self.assertEqual(set(result.serialized_variants),{'selected','pure'});self.assertEqual(result.selected_variant,'selected')
            only=model.save(path,variant='pure',return_format='result')
            self.assertEqual(only.serialized_variants,('pure',));self.assertEqual(only.selected_variant,'pure')

    def test_verbosity_uses_actual_receipts_and_does_not_change_ledger(self):
        events=[];output=[]
        for level in (0,1,2):
            model=morphtree.MorphTreeClassifier(verbosity=level);model.last_attempt_={'events':[]};model._ledger=Ledger()
            model._ledger.call_id='1'*32
            with redirect_stderr(io.StringIO()) as stream:
                model._event('CALL_STARTED',engine_sha256='0'*64,scope='PRIVATE_QUALITY019_NOT_PUBLISHED',requested_task='classification')
                emit_fit_progress(level,'MUTATION_AUDIT',dict(generation=0,decision='ROLLBACK',row='DO_NOT_DISPLAY'))
                emit_fit_progress(level,'OPTUNA_COMPLETE',dict(number=0,SEARCH=.25,parameters={'secret':'DO_NOT_DISPLAY'}))
                emit_fit_progress(level,'TERMINAL',dict(status='VALID_PARENT_RETAINED'))
            events.append(model.last_attempt_['events']);output.append(stream.getvalue())
        self.assertEqual(events[0],events[1]);self.assertEqual(events[1],events[2]);self.assertEqual(output[0],'')
        self.assertIn('Starting classification fit',output[1]);self.assertNotIn('Mutation attempt',output[1])
        self.assertIn('verified TRAIN parent retained',output[2]);self.assertNotIn('Fit completed',output[2])
        self.assertIn('Mutation attempt 1',output[2]);self.assertIn('internal SEARCH loss 0.25',output[2])
        self.assertNotIn('DO_NOT_DISPLAY',''.join(output))

    def test_broken_presentation_stream_does_not_raise(self):
        with patch('morphtree.product_quality.sys.stderr') as stream:
            stream.write.side_effect=OSError('broken stream')
            emit_fit_progress(1,'TERMINAL',dict(status='STOPPED_NO_RETRY'))
        with redirect_stderr(io.StringIO()) as stream:
            emit_fit_progress(1,'TERMINAL',dict(status='COMPLETED',checkpoint_warning={'error':'x'}))
        self.assertIn('checkpoint not written',stream.getvalue())
        self.assertIn('independent TEST was not evaluated',stream.getvalue())

    def test_training_report_round_trip_and_overwrite_guard(self):
        import json
        model = fixtures.ScalableProduct().model()
        snapshot = model.training_report()
        self.assertFalse(snapshot['summary']['SEARCH_is_independent_TEST'])
        self.assertEqual(snapshot['costs']['new_training_from_this_query'], 0)
        self.assertEqual(snapshot['summary']['active_variant'], 'selected')
        self.assertFalse(snapshot['summary']['SEARCH_loss_applies_to_active_model'])
        with self.assertRaises(ValueError):
            model.plot_importance(report={'method': 'reference_contrast'})
        fixed = fixtures.ScalableProduct().model()
        fixed.report_.update(scope='FIXED_PROGRAM_TRAINING', stop_reason='FROZEN_PROGRAM_TRAINING_COMPLETE')
        fixed_summary = fixed.training_report()['summary']
        self.assertEqual(fixed_summary['Optuna_outcome'], 'NOT_RUN')
        self.assertEqual(fixed_summary['stop_reason'], fixed.stop_reason_)
        self.assertIn('Fixed program training completed', str(fixed.training_report()))
        model.report_['structural_stop_reason'] = 'MUTATION_ATTEMPT_LIMIT'
        limited = model.training_report()
        self.assertIn('Mutation attempt limit reached', str(limited))
        self.assertIn('Mutation attempt limit reached', limited._repr_html_())
        self.assertEqual(limited['summary']['stop_reason'], 'MUTATION_ATTEMPT_LIMIT')
        del model.report_['structural_stop_reason']
        self.assertFalse(model.export_options()['trainer_supported'])
        with tempfile.TemporaryDirectory() as work:
            for ext in ('json', 'csv', 'html'):
                path = Path(work) / ('summary.' + ext)
                self.assertEqual(model.training_report().export(path), path)
                content = path.read_text(encoding='utf8')
                self.assertIn('binary', content)
                if ext == 'json':
                    self.assertEqual(json.loads(content), snapshot)
                with self.assertRaises(FileExistsError):
                    model.training_report().export(path)
                self.assertEqual(path.read_text(encoding='utf8'), content)
                model.training_report().export(path, overwrite=True)

    def test_standalone_html_structure_and_inline_notebook(self):
        from html.parser import HTMLParser
        from morphtree.reporting import TrainingReport

        class Audit(HTMLParser):
            def __init__(self):
                super().__init__()
                self.tags = []
                self.row_headers = 0

            def handle_starttag(self, tag, attrs):
                self.tags.append(tag)
                if tag == 'th' and dict(attrs).get('scope') == 'row':
                    self.row_headers += 1

        text = '<img src="example" onerror="event()">&'
        report = TrainingReport(summary={'task': text, 'active_variant': 'selected'},
                                costs={'stages': {'label': text}}, evolution=[], optimization=[])
        before = copy.deepcopy(report)
        with tempfile.TemporaryDirectory() as work:
            path = report.export(Path(work) / 'summary.html')
            document = path.read_text(encoding='utf8')
        for standalone, content in ((True, document), (False, report._repr_html_())):
            audit = Audit()
            audit.feed(content)
            self.assertEqual(audit.tags.count('main'), int(standalone))
            self.assertEqual(audit.tags.count('h1'), int(standalone))
            self.assertEqual(audit.tags.count('h2'), 3 if standalone else 0)
            self.assertEqual(audit.tags.count('caption'), 3)
            self.assertEqual(audit.tags.count('table'), 3)
            self.assertEqual(audit.row_headers, 5)
            self.assertNotIn('img', audit.tags)
            self.assertNotIn('script', audit.tags)
            self.assertIn('&lt;img', content)
        self.assertEqual(report, before)

    def test_graph_rankings_and_indices(self):
        from unittest.mock import Mock
        from test_feature_inspection import _fixture

        model = _fixture(constant=True)
        ax = Mock()
        report = dict(method='permutation', features=[
            dict(feature='useful', importance=0.2), dict(feature='negative', importance=-0.8)])
        self.assertIs(model.plot_importance(report=report, top=1, ax=ax), ax)
        self.assertEqual(ax.barh.call_args.args[1], [0.2])
        self.assertEqual(ax.set_yticks.call_args.args[1], ['useful'])
        local = dict(method='reference_contrast', features=['a', 'b'], output_names=['y'],
                     baseline=[0.6], predictions=[[0.0]], contributions=[[[0.2], [-0.8]]])
        model.plot_explanation(local, top=1, ax=ax)
        self.assertEqual(ax.barh.call_args.args[1], [-0.8])
        for key in ('row', 'output'):
            with self.assertRaisesRegex(IndexError, 'out of range'):
                model.plot_explanation(local, **{key: 1})
        for key in ('member', 'tree_index'):
            with self.assertRaisesRegex(IndexError, 'out of range'):
                model.plot_tree(**{key: 1})
        model.plot_tree(max_depth=6, ax=ax)
        self.assertEqual(ax.set.call_args.kwargs['ylim'], (-0.5, 0.5))
