"""Public2.0 call contracts; historical weights keep their original decoder."""
from pathlib import Path
import os


def validate_workdir(value):
    if value is None:return None
    if not isinstance(value,(str,os.PathLike)):
        raise ValueError('Existing local working directory required')
    value=os.fspath(value)
    if not isinstance(value,str) or not value:raise ValueError('Existing local working directory required')
    from ._experimental.admission import safe_path
    path=Path(value)
    # safe_path rejects links/reparse ancestors before resolving them.
    checked=safe_path(path.absolute(),path.absolute())
    if not checked.is_dir():raise ValueError('Existing local working directory required')
    return checked


class HistoricalModel:
    """A real subclass of the new facade with unchanged legacy learned state.

    Public inspection/IO use the original decoder/engine. A new fit uses the
    scalable controller and only replaces that historical state on success.
    """
    _historical_delegates=frozenset(('predict','predict_proba','score','save',
        'report','get_search_report',
        'get_mutation_history','cost_report','available_variants','save_recipe',
        'export_python','task_','classes_',
        'n_features_in_','feature_names_in_','best_family_','best_params_',
        'stop_reason_','_engine','_loaded_workspace'))

    def __getattribute__(self,name):
        state=object.__getattribute__(self,'__dict__')
        legacy=state.get('_historical_model')
        if legacy is not None and name in HistoricalModel._historical_delegates:
            if name=='_loaded_workspace':return getattr(legacy._engine,name)
            return getattr(legacy,name)
        return super().__getattribute__(name)

    def __sklearn_is_fitted__(self):
        return '_historical_model' in self.__dict__ or super().__sklearn_is_fitted__()

    def fit(self,X,y):
        historical=self.__dict__.pop('_historical_model',None)
        try:return super().fit(X,y)
        except BaseException:
            if historical is not None:self.__dict__['_historical_model']=historical
            raise

    def summary(self):
        if '_historical_model' not in self.__dict__:return super().summary()
        from .product_quality import ProductView
        legacy = self.__dict__['_historical_model']
        report = legacy.report()
        value = ProductView().summary()
        # The old event log uses operation names and cannot serve as a scalable fit ledger.
        split = next((event for event in report.get('events', ()) if event.get('operation') == 'split'), {})
        train, search = split.get('TRAIN'), split.get('SEARCH')
        train_rows = len(train) if isinstance(train, list) else None
        search_rows = len(search) if isinstance(search, list) else None
        role = 'TRAIN' if report.get('final_model_role') == 'TRAIN_FITTED_SEARCH_SELECTED' else None
        roles = value['data_roles']
        roles['TRAIN'].update(rows=train_rows, final_fit_source_rows=train_rows if role == 'TRAIN' else None,
                              final_fit_source_role=role)
        roles['SEARCH']['rows'] = search_rows
        roles['OOF']['diagnoses'] = None
        variant = report.get('exported_variant')
        active = report.get('variants', {}).get(variant, {})
        active_loss = active.get('SEARCH_primary') if role == 'TRAIN' else None
        morphing = report.get('morphing', {})
        trials = report.get('trials', ())
        value.update(estimator=type(self).__name__,state='fitted',fit_status='HISTORICAL_MODEL_LOADED',
            task=self.task_,family=getattr(legacy,'best_family_',None),program=legacy.get_algorithm_program(),
            selection_metric='MSE' if self.task_=='regression' else 'log-loss',
            active_variant=variant, active_training_role=role, SEARCH_loss=report.get('SEARCH_primary'),
            active_model_SEARCH_loss=active_loss, SEARCH_loss_applies_to_active_model=active_loss is not None,
            selection_loss_scope='Recorded historical internal SEARCH',
            mutations_proposed=len(morphing['attempted']) if isinstance(morphing.get('attempted'), list) else None,
            mutations_accepted=len(morphing['accepted']) if isinstance(morphing.get('accepted'), list) else None,
            mutations_rolled_back=len(morphing['rollback']) if isinstance(morphing.get('rollback'), list) else None,
            NO_OP=None,generations_observed=None,stop_reason=report.get('stop_reason'),
            Optuna_trials=sum(trial.get('state') == 'COMPLETE' for trial in trials),Optuna_outcome=report.get('tuning'),
            total_seconds=report.get('wall_seconds'),total_process_cpu_seconds=report.get('process_cpu_seconds'),
            accepted_lineage_depth=None,second_generation_candidate_trained=None,second_generation_retained=None,
            lineage_scope='Consult the unchanged historical mutation history; new-schema depth is not inferred',
            compatibility_scope='HISTORICAL_DECODER_PRESERVED_NO_NEW_DISCOVERY')
        return value

    def get_numeric_report(self,*,attempt=False):
        if attempt or '_historical_model' not in self.__dict__:return super().get_numeric_report(attempt=attempt)
        from copy import deepcopy
        from .product_quality import NumericReport

        report = self.__dict__['_historical_model'].report()
        trials = [dict(number=row['number'], SEARCH=row['SEARCH_primary'], parameters=row['params'])
                  for row in report.get('trials', ()) if row.get('state') == 'COMPLETE']
        variants = report.get('variants', {})
        active = variants.get(report.get('exported_variant'), {})
        baseline = variants.get('pure', {})
        return NumericReport(dict(events=[row for row in report.get('events', ())
                                         if row.get('operation') in ('structure_frozen','numeric_selection')],
            trials=trials,best_trial=min(trials,key=lambda row:(row['SEARCH'], row['number']),default=None),
            trial_outcomes=[dict(**row,outcome='COMPLETED_SELECTION_UNAVAILABLE') for row in trials],
            fit_status='HISTORICAL_MODEL_LOADED',trials_asked=None,trials_planned=None,trials_not_started=None,
            trial_numbers_without_result=None,baseline_parameters=baseline.get('params'),
            baseline_SEARCH=baseline.get('SEARCH_primary'),retained_parameters=active.get('params'),
            retained_SEARCH=active.get('SEARCH_primary'),active_model_parameters=deepcopy(self.best_params_),
            decision_reason=report.get('tuning'),metric_scope='Historical internal SEARCH evidence'))

    def get_mutation_evidence(self):
        if '_historical_model' not in self.__dict__:return super().get_mutation_evidence()
        import copy
        return copy.deepcopy([e for e in self.__dict__['_historical_model'].report().get('events',())
            if e.get('event') in ('INITIAL_PROGRAM','MUTATION_EVIDENCE','MUTATION_NO_OP','MUTATION_AUDIT','MUTATION_EQUIVALENCE')])

    def get_diagnostics(self, X=None, y=None, *, groups=None):
        historical = self.__dict__.get('_historical_model')
        if historical is None:
            return super().get_diagnostics(X, y, groups=groups)
        if X is None and y is None and groups is None:
            return {}
        from .loss_diagnostics import report
        return report(self, X, y, groups, legacy=historical._engine)

    def get_algorithm_program(self, *, variant='selected'):
        historical = self.__dict__.get('_historical_model')
        if historical is None:
            return super().get_algorithm_program(variant=variant)
        if variant == 'selected':
            return historical.get_algorithm_program()
        from ._experimental.integrated import learning_program

        recipe = self.get_recipe(variant=variant)
        recorded = historical.get_algorithm_program()
        retained = learning_program(dict(task=recipe['task'], family=recipe['family'],
                                         recipe=recipe['structure']))
        if retained != recorded:
            raise ValueError('Requested historical variant has no matching recorded learning program')
        return recorded

    def get_recipe(self, *, variant='selected'):
        historical = self.__dict__.get('_historical_model')
        if historical is None:
            return super().get_recipe(variant=variant)
        if variant == 'selected':
            return historical.get_recipe()
        # Use the same retained weights/variant admission as historical save_recipe.
        return historical._engine._variant(variant).best_recipe_

    def get_program_descriptor(self, *, variant='selected'):
        if '_historical_model' in self.__dict__:
            raise RuntimeError('Loaded historical model has no qualified current program descriptor; see get_recipe() for the historical recipe')
        return super().get_program_descriptor(variant=variant)

    def export_algorithm(self,path,*,return_format='result'):
        if '_historical_model' not in self.__dict__:return super().export_algorithm(path,return_format=return_format)
        # Legacy export_algorithm writes a runtime-dependent fragment. It
        # cannot satisfy the current autonomous-learner contract without a
        # compatible, verified freeze. Keep that original route explicit.
        raise ValueError('This historical model has no qualified autonomous training recipe; use export_training_fragment() for its original runtime-dependent export')

    def export_training_fragment(self,path):
        if '_historical_model' not in self.__dict__:return super().export_training_fragment(path)
        return self.__dict__['_historical_model'].export_algorithm(path)


def wrap_historical(legacy,facade,memory_budget):
    from .scalable import MorphTreeClassifier,MorphTreeRegressor
    if not hasattr(legacy,'_engine'):
        from . import estimators
        kind=estimators.MorphTreeRegressor if legacy.task_=='regression' else estimators.MorphTreeClassifier
        wrapped=kind.__new__(kind);wrapped._engine=legacy;legacy=wrapped
    kind=MorphTreeRegressor if legacy.task_=='regression' else MorphTreeClassifier
    params=legacy.get_params()
    params.update(memory_budget=memory_budget)
    # This is an ordinary Python subclass, not __class__ spoofing or a rewrite
    # of weights. get_params describes its next scalable refit, not old training.
    cls=type('Historical'+kind.__name__,(HistoricalModel,kind),{'__module__':__name__})
    obj=cls(**params);obj._historical_model=legacy
    return obj
