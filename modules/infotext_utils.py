# a1111 compatibility shim for `modules.infotext_utils`.
#
# In A1111, the paste-fields and infotext helpers lived in `modules/infotext_utils.py`.
# SD.Next moved most of that surface to `modules/generation_parameters_copypaste.py`
# and `modules/infotext.py`. Some third-party extensions still import `infotext_utils`
# (e.g. `from modules import script_callbacks, infotext_utils as send`), so this module
# re-exports the commonly used names under their original spelling.
from modules.infotext import parse as parse_generation_parameters, mapping as infotext_to_setting_name_mapping # pylint: disable=unused-import
from modules.generation_parameters_copypaste import ( # pylint: disable=unused-import
    paste_fields,
    field_names,
    image_from_url_text,
    add_paste_fields,
    get_all_fields,
    create_buttons,
    connect_paste_params_buttons,
    connect_paste,
    send_image,
    create_override_settings_dict,
    ParamBinding,
    reset,
)

paste_field_names = field_names


def infotext_to_image_settings(p, infotext: str):
    """Applies generation parameters from an infotext string onto a processing object.

    Best-effort a1111-compatible behavior: parses the infotext, maps known labels to
    processing parameter names via `mapping`, and sets values on `p` when `p` has the
    matching attribute. Unknown labels and type mismatches are skipped.
    """
    from modules.logger import log
    params = parse_generation_parameters(infotext)
    label_map = dict(infotext_to_setting_name_mapping)
    for key, val in params.items():
        attr = label_map.get(key, key)
        attr = attr.replace(' ', '_').replace('-', '_').lower()
        if not hasattr(p, attr):
            continue
        try:
            current = getattr(p, attr)
            if isinstance(current, bool):
                setattr(p, attr, bool(val))
            elif isinstance(current, int) and not isinstance(current, bool):
                setattr(p, attr, int(float(val)))
            elif isinstance(current, float):
                setattr(p, attr, float(val))
            else:
                setattr(p, attr, val)
        except (TypeError, ValueError) as e:
            log.warning(f'infotext_to_image_settings: failed to set {attr}="{val}": {e}')
