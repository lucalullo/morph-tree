"""Evidence-bounded public capabilities; this catalogue grants no new operators."""
import copy,html
from .product_quality import _display_value

_CAPABILITIES={
 'schema':'MORPHTREE_CAPABILITY_CATALOG_1',
 'native_families':{
  'boost':{'state':'DEFAULT_NATIVE','ordinary_fit':True,'tasks':['binary','multiclass','regression'],'predictive_superiority':'NOT_CLAIMED'},
  'bag':{'state':'DEFAULT_NATIVE','ordinary_fit':True,'tasks':['binary','multiclass','regression'],'predictive_superiority':'NOT_CLAIMED'}},
 'operators':{
  'split_program:objective_balance':{'state':'DEFAULT_NATIVE','ordinary_fit':True,'evidence':'C40 technical qualification; no universal predictive benefit'},
  'growth_policy:depthwise':{'state':'DEFAULT_NATIVE_WITH_NO_OP_GUARD','ordinary_fit':True,'condition':'Skipped where growth cannot change execution, including at most one split'},
  'growth_policy:lookahead':{'state':'EXPLICIT_EXISTING_PRIMITIVE_NOT_DEFAULT_NOMINATION','ordinary_fit':False,'reason':'Native bounded fallback exists; P8 nomination and new profile transfer remain unqualified'},
  'growth_program:atomic_v1':{'state':'QUALIFIED_EXACT_PROGRAMS_PRIVATE_OPT_IN','ordinary_fit':False,'exact_frozen_programs':10,'reason':'Four previous Boost/regression programs plus six new source/isolated parity profiles:binary atomic2 Boost,multiclass atomic3 Boost,regression/binary atomic2 Bag,multiclass atomic3 Bag,and another regression composition geometry. Three numeric features,TRAIN384,binary2/multiclass3 tested classes,Python Windows3.12. Exact programs/parameters/default seeds only;not categorical/native-C/general-geometry or predictive-search/default qualification'},
  'growth_program:frontier':{'state':'QUALIFIED_EXACT_PROGRAMS_EXPLICIT_OPERATOR','ordinary_fit':False,'explicit_fit_operator':True,'default_enabled':False,'exact_frozen_programs':12,'tasks':['regression','binary','multiclass'],'families':['boost','bag'],'reason':'Existing gain32 frontier2/frontier3;12exact isolated-refit profiles. Explicit operators=(growth_program:frontier,) only;no general guided predictive or default promotion'},
  'growth_program:frontier_partitions':{'state':'CONDITIONAL_AUTOMATIC_NOMINATION','ordinary_fit':True,'default_enabled':True,'exact_frozen_programs':12,'tasks':['regression','binary','multiclass'],'families':['boost','bag'],'predictive_advantage_qualified':False,'condition':'Adaptive auto dispatch requires bounded TRAIN support and a first-tree quadratic certificate. A proposed child must still pass SEARCH. The 12 historical isolated-refit profiles have their own bounds.'},
  'growth_program:typed_composed':{'state':'CONDITIONAL_AUTOMATIC_NOMINATION','ordinary_fit':True,'default_enabled':True,'tasks':['regression'],'families':['boost'],'predictive_advantage_qualified':False,'condition':'Adaptive auto dispatch uses the existing typed profile: one estimator, depth two, three or four leaves, at most 255 bins and three fully observed numeric features. The ordinary bank remains available if the first typed proposal bank is empty.'},
  'temporary_parents_v1':{'state':'PRIVATE_OPT_IN_TECHNICAL_EVIDENCE_ONLY','ordinary_fit':False,'reason':'Retained genuine lineage/final-selection evidence;preregistered group bound,meaningful difference and independence assumptions still required. One final program;no general predictive/default promotion'},
  'P8_conditional_concordance':{'state':'NOT_QUALIFIED_FOR_UTILITY_FORECAST','ordinary_fit':False,'reason':'195/200 triggers in a known-null control with prescribed stalled donor; not a native full-policy false-positive rate'},
  'affine_functional_leaves':{'state':'EXPERIMENTAL_RESEARCH_ONLY','ordinary_fit':False,'reason':'Independent predictive selection not qualified'},
  'logistic_functional_leaves':{'state':'EXPERIMENTAL_RESEARCH_ONLY','ordinary_fit':False,'reason':'Binary technical/OOF/P2 and restricted autonomous export verified; recall and transfer regressions remain'},
  'sparse_functional_mutation':{'state':'EXPERIMENTAL_RESEARCH_ONLY','ordinary_fit':False,'reason':'Restricted binary final-P2 export parity; general selection not qualified'},
  'split_leaf_composition':{'state':'EXPERIMENTAL_RESEARCH_ONLY','ordinary_fit':False,'reason':'Executable quarantine and rollback; predictive benefit not generally established'},
  'oblique_split':{'state':'EXPERIMENTAL_RESTRICTED_PROFILE','ordinary_fit':False,'reason':'Research profiles only, not this estimator grammar'},
  'covariant_normalisation_transport':{'state':'MATHEMATICAL_COMPONENT_NOT_DEFAULT','ordinary_fit':False,'reason':'Equivalent-coordinate correctness does not establish a predictive benefit'},
  'witness_admission':{'state':'SUSPENDED_FOR_GENERAL_PROMOTION','ordinary_fit':False,'reason':'No general advantage demonstrated'},
  'double_search':{'state':'SUSPENDED_FOR_GENERAL_PROMOTION','ordinary_fit':False,'reason':'No sufficient benefit over pooled-data control'},
  'systematic_geometry_freeze':{'state':'REJECTED_AS_GENERAL_POLICY','ordinary_fit':False,'reason':'Can prevent necessary changes and produced regressions'}},
 'learning_cycle':['native_screening','parent','OOF_diagnosis','structural_proposal','descendant_training','SEARCH_accept_or_rollback','next_generation','single_program_freeze','optional_final_Optuna','refit'],
 'diagnostic_guidance':{'state':'LEGACY_HEURISTIC_TECHNICAL_SCOPE','superiority_over_blind':'NOT_QUALIFIED', 'OOF_scope':'CONDITIONAL_ON_SELECTED_PROGRAM', 'whole_adaptive_procedure_OOF':False},
 'autonomous_training_export':{'ordinary_native_profile':['boost','bag'],'qualified_exact_profiles':40,'preserved_named_P12_profiles':36,'authenticated_historical_C40_Titanic_programs':4,'new_training_in_reconciliation':0,'meaning':'Retrain the frozen learning programme without MorphTree; does not rerun screening or evolution','matching_parameter_contract_supported':True,'public_export_requires':'A matching exact certificate or a matching qualified parameter-family contract, including its executable and environment restrictions','unqualified_program':'Explicit error before writing;source generation is a separate unqualified private operation','unsupported_structure':'Explicit error; no substitute learner','functional_research_exports':'Restricted separate research artifacts; not export_algorithm support in this estimator'},
 'qualification':{'release_version':'2.3.0','verified_platform':'Historical export C40 scope: Windows x64 / CPython 3.12.10','other_platforms':'Final 2.3.0 installed-artifact qualification pending; no support beyond verified environments is inferred','SEARCH':'Internal selection, not independent TEST','publication_approved':False,'performance_guarantee':False}}

class CapabilityReport(dict):
 def __repr__(self):
  return 'MorphTree capabilities\n'+'\n'.join(k+': '+v['state'] for k,v in self['operators'].items())
 def _repr_html_(self):
  rows=''.join('<tr><th scope="row">'+html.escape(k)+'</th><td>'+html.escape(v['state'])+'</td><td>'+_display_value(v['ordinary_fit'])+'</td></tr>' for k,v in self['operators'].items())
  return '<section><h4>MorphTree capabilities</h4><table><tr><th scope="col">Operator</th><th scope="col">Evidence status</th><th scope="col">Ordinary fit</th></tr>'+rows+'</table><p>Evidence status describes the qualification scope. Ordinary fit shows which operators are eligible without experimental opt-in.</p></section>'

def capabilities(*,include_experimental=True):
 """Return an isolated readable catalogue; never changes training controls."""
 if type(include_experimental) is not bool:raise ValueError('include_experimental must be boolean')
 value=copy.deepcopy(_CAPABILITIES)
 if not include_experimental:value['operators']={k:v for k,v in value['operators'].items() if v['ordinary_fit']}
 return CapabilityReport(value)
