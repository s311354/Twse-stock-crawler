"""Purged chronological calibration of executed, cost-net position cycles.

A decision-conditional beta base rate is a baseline, not stock-specific skill.
Final validation and archive/source authorization belong to the caller.
"""
import math
from domain.les_v7.contracts import identity as digest

VERSION = 'EXECUTED_TRADE_DECISION_BETA_R1'
DECISIONS = ('BUY', 'BUY_SMALL')


def rules():
    return dict(version=VERSION, estimator='DECISION_STRATIFIED_BETA_1_1_BASE_RATE',
        target='PROFIT_CONDITIONAL_ON_EXECUTED_NONFLAT_COMPLETE_POSITION_CYCLE',
        payoff='TRAINING_ONLY_CONDITIONAL_MEAN_NET_RETURN_BINARY_APPROXIMATION',
        minimumTraining=200, minimumTrainingPerDecision=50, minimumTrainingClass=20,
        folds=5, minimumOOF=50, minimumOOFPerDecision=20,
        minimumValidation=50, minimumValidationPerDecision=20, minimumValidationClass=5,
        maximumBrier=.25, maximumAbsoluteCalibrationGap=.10,
        selection='ONE_PREDECLARED_MODEL_NO_HOLDOUT_TUNING',
        accountValidation='RECOMPUTE_NATIVE_RESEARCH_WITH_ACTUAL_KELLY_LEDGER',
        historicalInformationSetCertified=False, approvedForLive=False)


def effective(rows):
    return [r for r in rows if r['netReturn'] != 0]


def estimate(rows, spec):
    result = {}
    rows = effective(rows)
    if len(rows) < spec['minimumTraining']:
        raise ValueError('KELLY_INSUFFICIENT_MATURE_TRAINING_CYCLES')
    for decision in DECISIONS:
        selected = [r for r in rows if r['decision'] == decision]
        wins = [r['netReturn'] for r in selected if r['netReturn'] > 0]
        losses = [-r['netReturn'] for r in selected if r['netReturn'] < 0]
        if (len(selected) < spec['minimumTrainingPerDecision']
                or min(len(wins), len(losses)) < spec['minimumTrainingClass']):
            raise ValueError('KELLY_INSUFFICIENT_DECISION_CLASS_SUPPORT:' + decision)
        result[decision] = dict(probability=(len(wins)+1)/(len(selected)+2),
            netWinReturn=math.fsum(wins)/len(wins), netLossReturn=math.fsum(losses)/len(losses),
            samples=len(selected), wins=len(wins), losses=len(losses))
        if not 0 < result[decision]['netLossReturn'] <= 1:
            raise ValueError('KELLY_NET_LOSS_MODEL_INVALID')
    return result


def score(predictions, spec, *, validation):
    issues = []
    prefix = 'VALIDATION' if validation else 'OOF'
    minimum = spec['minimumValidation'] if validation else spec['minimumOOF']
    per_decision = spec['minimumValidationPerDecision'] if validation else spec['minimumOOFPerDecision']
    if len(predictions) < minimum:
        issues.append('KELLY_'+prefix+'_SAMPLE_SHORTFALL')
    metrics = {}
    for decision in DECISIONS:
        rows = [r for r in predictions if r['decision'] == decision]
        n = len(rows)
        if n < per_decision:
            issues.append('KELLY_'+prefix+'_DECISION_SHORTFALL:'+decision)
        if not rows:
            continue
        wins = sum(r['won'] for r in rows)
        if validation and min(wins, n-wins) < spec['minimumValidationClass']:
            issues.append('KELLY_VALIDATION_CLASS_SHORTFALL:'+decision)
        brier = math.fsum((r['probability']-int(r['won']))**2 for r in rows)/n
        gap = abs(math.fsum(r['probability'] for r in rows)/n - wins/n)
        metrics[decision] = dict(samples=n, wins=wins, losses=n-wins, brier=brier,
            meanProbability=math.fsum(r['probability'] for r in rows)/n, observedProfitRate=wins/n,
            absoluteCalibrationGap=gap)
        if brier > spec['maximumBrier']:
            issues.append('KELLY_'+prefix+'_BRIER_FAILED:'+decision)
        if gap > spec['maximumAbsoluteCalibrationGap']:
            issues.append('KELLY_'+prefix+'_CALIBRATION_GAP_FAILED:'+decision)
    return dict(passed=not issues, issues=issues, byDecision=metrics, samples=len(predictions))


def fit(rows, sessions, spec=None):
    """Five expanding folds; a fit may use only labels CLOSED before its start.

    Fold boundaries depend on the precommitted session sequence, never profit.
    The first sixth is a warm-up. Unsupported folds are reported, not skipped
    until a flattering score appears. The final estimator sees training only.
    """
    spec = spec or rules()
    if sessions != sorted(set(sessions)) or len(sessions) < 6:
        raise ValueError('KELLY_ORDERED_TRAINING_SESSIONS_REQUIRED')
    allowed = set(sessions)
    for row in rows:
        value=row.get('netReturn')
        if (row.get('decision') not in DECISIONS or type(row.get('won')) is not bool
                or isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                or value < -1 or row['won'] != (value > 0)):
            raise ValueError('KELLY_EXECUTED_RETURN_LABEL_INVALID')
    if any(r['entryDate'] not in allowed or r['exitDate'] not in allowed or r['exitDate'] < r['entryDate'] for r in rows):
        raise ValueError('KELLY_LABEL_OUTSIDE_TRAINING_PARTITION')
    if len({(r['symbol'], r['entryDate']) for r in rows}) != len(rows):
        raise ValueError('KELLY_DUPLICATE_POSITION_CYCLE')
    final = estimate(rows, spec)
    predictions, folds, issues = [], [], []
    for i in range(1, spec['folds']+1):
        start = len(sessions)*i//(spec['folds']+1)
        end = len(sessions)*(i+1)//(spec['folds']+1)
        first, last = sessions[start], sessions[end-1]
        past = [r for r in rows if r['exitDate'] < first]
        test = effective([r for r in rows if first <= r['entryDate'] <= last])
        # Early folds need class support, but not the final fit's 200 samples.
        fold_spec = dict(spec, minimumTraining=40, minimumTrainingPerDecision=20, minimumTrainingClass=5)
        try:
            params = estimate(past, fold_spec)
        except ValueError as error:
            issues.append('KELLY_OOF_FOLD_UNSUPPORTED:'+str(i))
            folds.append(dict(fold=i, start=first, end=last, training=len(past), error=str(error)))
            continue
        folds.append(dict(fold=i, start=first, end=last, training=len(past),
            latestTrainingExit=max(r['exitDate'] for r in past), parameters=params))
        predictions.extend(dict(r, fold=i, probability=params[r['decision']]['probability']) for r in test)
    metrics = score(predictions, spec, validation=False)
    issues.extend(metrics['issues'])
    return dict(estimator=VERSION, parameters=final, folds=folds, oof=metrics,
        predictions=predictions, acceptedForValidation=not issues, issues=issues,
        trainingLabelId=digest(rows))


