from unittest.mock import Mock

import pytest

from src.workspace_crops import CUTOFF, ENCODER_KEY, REVISION, crop_query_classes, search_options


@pytest.mark.parametrize('query,classes', [
    ('A red wheeled suitcase in the waiting room.', (28,)),
    ('A laptop placed on a bench.', (63,)),
    ('A mobile phone on the bench', None),
    ('a suitcase and backpack', None),
    ('a laptop bag', None),
    ('a suitcase or laptop', None),
    ('a suitcase without a phone', None),
    ('A person in an orange shirt carrying a shoulder bag.', None),
])
def test_crop_query_class_routing(query, classes):
    assert crop_query_classes(query) == classes


@pytest.mark.parametrize('enabled,complete', [(False, True), (True, False)])
def test_workspace_preserves_ranking_when_off_or_any_coverage_is_missing(enabled, complete):
    store = Mock()
    store.crop_search_setting.return_value = enabled
    store.has_crop_scope.return_value = complete
    assert search_options(store, {'visual_weight': 1}) == {'exclude_versioned_crops': True}
    if not enabled:
        store.has_crop_scope.assert_not_called()


def test_crop_search_uses_frozen_cutoff_and_only_the_authorized_scope():
    store = Mock()
    store.crop_search_setting.return_value = True
    store.has_crop_scope.return_value = True
    scope = {'camera_ids': ['allowed'], 'camera_id': 'allowed', 'video_id': 'recording'}
    options = search_options(store, scope | {'visual_weight': 1, 'text_weight': 1})
    store.has_crop_scope.assert_called_once_with(REVISION, ENCODER_KEY, **scope)
    assert options == dict(variant='crop', crop_revision=REVISION, text_weight=0,
                           min_visual_similarity=CUTOFF, min_text_similarity=None)


def test_text_only_search_does_not_consult_crop_setting():
    store = Mock()
    assert search_options(store, {'visual_weight': 0}) == {}
    store.crop_search_setting.assert_not_called()
