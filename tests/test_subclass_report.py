def test_recompute_uses_inclusive_validation_gate_before_parent_rejection():
    from src.subclass_report import recompute_condition

    def row(name, role, cohort, leaf, parent_score, child_score, parent_pred='', leaf_pred=''):
        return {
            'image_partition': 'train', 'image_filename': name,
            'role': role, 'cohort': cohort, 'true_parent_id': '1', 'true_leaf_id': str(leaf),
            'routed_parent_id': '1', 'routed_leaf_id': '4',
            'parent_score': str(parent_score), 'child_score': str(child_score),
            'predicted_parent_id': str(parent_pred), 'predicted_leaf_id': str(leaf_pred),
        }

    rows = [
        row(str(i), 'known_val', '', 4, 0.3 if i == 19 else 0.2, 0.5 if i >= 18 else 0)
        for i in range(20)
    ] + [
        row('known', 'eval', 'A', 4, 0.1, 0.1, 1, 4),
        row('held-out-1', 'eval', 'B', 5, 0.4, 0.5, 3, 87),
        row('held-out-2', 'eval', 'B', 5, 0.1, 0.6, 1, 87),
    ]
    truth = {
        ('train', row['image_filename']): (
            row['role'], row['cohort'], 1, int(row['true_leaf_id'])
        )
        for row in rows
    }

    metrics, _ = recompute_condition(rows, truth, {4: 1})

    assert metrics['child_threshold'] == 0.5
    assert metrics['child_validation_acceptance'] == 1
    assert metrics['parent_validation_acceptance'] == 0.95
    assert metrics['child_sfr'] == 0.5
    assert metrics['child_auroc'] == 1
    assert metrics['support_b'] == 2
    assert metrics['predicted_novel_parent'] == 1
    assert metrics['predicted_novel_leaf'] == 2


def test_pairs_use_seedless_full_view_and_matched_score_scope_conditions():
    from src.subclass_report import paired_rows

    rows = [
        {
            'split': 'research-child-0', 'split_identity': 'abc', 'backbone': 'clip',
            'classifier': 'flat', 'score': 'msp', 'scope': scope,
            'coverage': coverage, 'mask_seed': seed,
            'child_sfr': str(sfr if scope == 'global' else sfr - 0.1),
            'child_auroc': '0.7' if scope == 'global' else '0.8',
            'child_validation_acceptance': (
                '1.0' if seed == '22' and scope == 'within-parent' else '0.95'
            ),
        }
        for coverage, seed, sfr in [
            ('0.25', '11', 0.2), ('0.25', '22', 0.4), ('0.5', '11', 0.3),
            ('0.5', '22', 0.5), ('1.0', '', 0.6),
        ]
        for scope in ('global', 'within-parent')
    ]
    rq1, rq2 = paired_rows(rows)

    assert len(rq1) == 8
    assert {(row['coverage'], row['mask_seed']) for row in rq1} == {
        ('0.25', '11'), ('0.25', '22'), ('0.5', '11'), ('0.5', '22'),
    }
    assert {row['full_child_sfr'] for row in rq1 if row['scope'] == 'global'} == {0.6}
    assert len(rq2) == 5
    assert {row['mask_seed'] for row in rq2 if not row['equal_child_validation_acceptance']} == {'22'}
    assert all(row['delta_child_sfr'] < 0 < row['delta_child_auroc'] for row in rq2)
