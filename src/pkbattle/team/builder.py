"""队伍构建器（移植自 PokePilot `common/pokemon_builder.py`）。

职责不变：
    - detect/OCR/usage → 规范队伍 JSON
    - 我方：中文→英文映射、EV/性格反推
    - 对方：按使用率补招式/道具/特性，能力值给区间
"""
import json
import os

from . import assets
from .models import Ability, EvoForm, HeldItem, Move, Pokemon
from .pokedb import PokeDB, RosterDB, UsageDB, _fuzzy_match

_EVOFORM_TYPES = {"mega", "mega-nium", "mega-x", "mega-y", "mega-z", "mega z",
                  "blade-forme", "hero"}


def _sprite_exists(folder, name):
    return bool(name) and os.path.exists(
        assets.resource_path("sprites", folder, name))


def _form_sprite_key(evo_poke, shiny=False):
    """形态（Mega 等）立绘的 sprite_key；shiny=True 时优先闪光版。

    闪光图命名规律：名单里的 `sprite_shiny`（多数为「原名 + ' shiny.png'」），
    文件在 champions_shiny，个别仍留在 champions；都没有就回退普通立绘，
    保证切形态时不会出现空白卡。
    """
    normal = evo_poke.get("sprite") or ""
    if shiny:
        cand = [evo_poke.get("sprite_shiny") or ""]
        if normal:
            cand.append(os.path.splitext(normal)[0] + " shiny.png")
        for name in cand:
            if _sprite_exists("champions_shiny", name):
                return "sprites/champions_shiny/%s" % name
        for name in cand:
            if _sprite_exists("champions", name):
                return "sprites/champions/%s" % name
    if normal:
        return "sprites/champions/%s" % normal
    return None


def calc_stat(base_stat, ev=0, nature=1.0):
    """单项能力值：int((基础值 + 20 + EV) × 性格修正)。

    不带性格修正时（nature=1.0）等价于 基础值+20+EV，UI 侧据此算「无修正」区间。
    """
    try:
        return int((float(base_stat) + 20 + float(ev)) * float(nature))
    except (TypeError, ValueError):
        return 0


class PokemonBuilder:
    def __init__(self, db=None, usage_db=None):
        self.db = db or PokeDB()
        self.usage_db = usage_db or UsageDB()
        self.roster = {"pokemon": RosterDB().get_all()}
        self.pokechamdb_cache = self.usage_db.get_all()
        self._seasons = sorted(self.usage_db.get_seasons(),
                               key=lambda s: int(str(s).split("-")[-1])
                               if str(s).split("-")[-1].isdigit() else -1,
                               reverse=True)
        self._fallback_cache = {}
        self.type_effectiveness = self._load_type_effectiveness()

    # ---- 数据 ------------------------------------------------------------
    def _load_type_effectiveness(self):
        path = assets.resource_path("type_effectiveness.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                return {}
        return {}

    def _fallback_usage(self, slug):
        if slug in self._fallback_cache:
            return self._fallback_cache[slug]
        fmt = self.usage_db.DEFAULT_FORMAT
        default = self.usage_db.default_season()
        for season in self._seasons:
            if season == default:
                continue
            entry = self.usage_db.get_pokemon_usage(slug, season, fmt)
            if entry:
                self._fallback_cache[slug] = entry
                return entry
        self._fallback_cache[slug] = {}
        return {}

    def read_pokechamdb(self, slug, name=""):
        info = self.pokechamdb_cache.get(slug) or self.pokechamdb_cache.get(name)
        if info:
            return info
        return self._fallback_usage(slug) or self._fallback_usage(name) or {}

    def read_pikalytics(self, slug, name=""):
        info = self.read_pokechamdb(slug, name)
        moves, items, abilities = {}, {}, {}
        for m in info.get("moves", [])[:10]:
            key = (m["name"] or "").lower().replace(" ", "-")
            moves[key] = moves.get(key, 0) + (m.get("pct") or 0)
        for i in info.get("items", [])[:3]:
            key = (i["name"] or "").lower().replace(" ", "-")
            items[key] = items.get(key, 0) + (i.get("pct") or 0)
        for a in info.get("abilities", [])[:3]:
            key = (a["name"] or "").lower().replace(" ", "-")
            abilities[key] = abilities.get(key, 0) + (a.get("pct") or 0)
        pack = lambda d: [(k, "%.1f%%" % v) for k, v in d.items()]  # noqa: E731
        return pack(moves), pack(items), pack(abilities)

    # ---- 中文名保守纠错（草稿用） --------------------------------------
    def _correct_zh_name(self, zh_text, mapping, known_exact=None):
        if not zh_text or not mapping:
            return zh_text
        zh_norm = self.db._normalize_text(zh_text)
        if zh_norm in mapping:
            return zh_norm
        if known_exact and zh_norm in known_exact:
            return zh_text
        matched = _fuzzy_match(zh_norm, mapping)
        return matched if matched != zh_norm else zh_text

    def correct_move_cards(self, move_cards):
        corrected = []
        for mc in move_cards:
            mc = dict(mc)
            mc["ability"] = self._correct_zh_name(
                mc.get("ability", ""), self.db.get_ability_mappings())
            mc["held_item"] = self._correct_zh_name(
                mc.get("held_item", ""), self.db.get_item_mappings(),
                known_exact=self.db.get_all_item_zh_names())
            mc["moves"] = [self._correct_zh_name(m, self.db.get_move_mappings())
                           for m in mc.get("moves", [])]
            corrected.append(mc)
        return corrected

    # ---- 数值 ------------------------------------------------------------
    @staticmethod
    def _calc_hp(base_stat, ev=0):
        return base_stat + 75 + ev

    @staticmethod
    def _calc_stat(base_stat, ev=0, nature=1.0):
        return calc_stat(base_stat, ev, nature)

    def parse_nature_string(self, nature_str):
        natures = {k: 1.0 for k in
                   ("hp", "attack", "defense", "sp_atk", "sp_def", "speed")}
        if not nature_str:
            return natures
        if "↑" in nature_str:
            natures[nature_str.split("↑")[0].strip()] = 1.1
        if "↓" in nature_str:
            natures[nature_str.split("↓")[0].split("/")[-1].strip()] = 0.9
        return natures

    def calc_ev_from_stats(self, pokemon):
        evs = {}
        natures = self.parse_nature_string(pokemon.nature)
        for key in ("hp", "attack", "defense", "sp_atk", "sp_def", "speed"):
            if key not in pokemon.stats or key not in pokemon.base_stats:
                continue
            actual = pokemon.stats[key]
            base = pokemon.base_stats[key]
            nature = 1.0 if key == "hp" else natures.get(key, 1.0)
            if key == "hp":
                ev = actual - base - 75
            else:
                ev = int(actual / nature) - base - 20
            ev = max(0, ev)
            calc = self._calc_hp(base, ev) if key == "hp" \
                else self._calc_stat(base, ev, nature)
            if calc < actual:
                ev += 1
            evs[key] = min(ev, 32)
        return evs

    @staticmethod
    def _feasible_evs(base_stat, modifier, actual_stat):
        num = round(modifier * 100)
        return [ev for ev in range(33)
                if (base_stat + 20 + ev) * num // 100 == actual_stat]

    @staticmethod
    def _pick_ev(ev_set, read_ev):
        if read_ev is not None and read_ev in ev_set:
            return int(read_ev)
        return int(ev_set[len(ev_set) // 2])

    def infer_nature_and_evs(self, base_stats, actual_stats, ev_reads=None):
        ev_reads = {k: int(v) for k, v in (ev_reads or {}).items() if v is not None}
        warnings = []
        evs = {}
        up_key = down_key = None
        candidates = {}
        options_map = {}

        hp_actual = actual_stats.get("hp")
        hp_base = base_stats.get("hp")
        if hp_actual is not None and hp_base is not None:
            ev_hp = hp_actual - hp_base - 75
            read_hp = ev_reads.get("hp")
            if not 0 <= ev_hp <= 32:
                fallback = read_hp if read_hp is not None else max(ev_hp, 0)
                warnings.append("HP 反推 EV=%s 越界，按 %s 兜底" % (ev_hp, fallback))
                ev_hp = min(max(int(fallback), 0), 32)
            elif read_hp is not None and read_hp != ev_hp:
                warnings.append("HP 加点读数 %s 与公式反推 %s 不一致，以公式为准"
                                % (read_hp, ev_hp))
            evs["hp"] = int(ev_hp)

        for key in ("attack", "defense", "sp_atk", "sp_def", "speed"):
            actual = actual_stats.get(key)
            base = base_stats.get(key)
            if actual is None or base is None:
                continue
            options = {}
            for m in (1.1, 1.0, 0.9):
                ev_set = self._feasible_evs(base, m, actual)
                if ev_set:
                    options[m] = ev_set
            if not options:
                warnings.append("%s: 实际值 %s 无法匹配任何性格修正（可能误读）" % (key, actual))
                evs[key] = min(max(actual - base - 20, 0), 32)
                continue
            options_map[key] = options
            read_ev = ev_reads.get(key)
            chosen = None
            if read_ev is not None:
                hits = {m for m in options if read_ev in options[m]}
                if len(hits) == 1:
                    chosen = next(iter(hits))
                elif not hits:
                    warnings.append("%s: 加点读数 %s 与公式矛盾（可能误读）" % (key, read_ev))
            if chosen is not None:
                evs[key] = self._pick_ev(options_map[key][chosen], read_ev)
                if chosen == 1.1:
                    up_key = up_key or key
                elif chosen == 0.9:
                    down_key = down_key or key
            else:
                candidates[key] = set(options)

        for key, cands in candidates.items():
            allowed = [m for m in (1.0, 1.1, 0.9) if m in cands]
            allowed = [m for m in allowed
                       if m == 1.0
                       or (m == 1.1 and up_key is None)
                       or (m == 0.9 and down_key is None)]
            if not allowed:
                warnings.append("%s: 候选修正 %s 与已确定的升/降冲突" % (key, sorted(cands)))
                chosen = min(cands)
            else:
                chosen = allowed[0]
                if len(allowed) > 1:
                    pretty = {1.1: "↑", 0.9: "↓", 1.0: "无修正"}
                    alts = ", ".join(
                        "%s(EV %s)" % (pretty[m],
                                       self._pick_ev(options_map[key][m], None))
                        for m in allowed[1:])
                    warnings.append("%s: 性格修正存在歧义，按「%s」处理（其它可行: %s）"
                                    % (key, pretty[chosen], alts))
            evs[key] = self._pick_ev(options_map[key][chosen], ev_reads.get(key))
            if chosen == 1.1:
                up_key = key
            elif chosen == 0.9:
                down_key = key

        nature = ""
        if up_key and down_key:
            nature = "%s↑/%s↓" % (up_key, down_key)
        elif up_key:
            nature = "%s↑" % up_key
        elif down_key:
            nature = "%s↓" % down_key
        return nature, evs, warnings

    def calc_opponent_stats_range(self, base_stats):
        out = {}
        for key in ("hp", "attack", "defense", "sp_atk", "sp_def", "speed"):
            base = base_stats.get(key, 0)
            if key == "hp":
                out[key] = [self._calc_hp(base, 0), self._calc_hp(base, 32)]
            else:
                out[key] = [self._calc_stat(base, 0, 0.9),
                            self._calc_stat(base, 32, 1.1)]
        return out

    # ---- 相克 ------------------------------------------------------------
    def cal_effectiveness(self, types):
        types = [t.lower() for t in types]
        effectiveness = {}
        for attack_type, chart in self.type_effectiveness.items():
            multiplier = 1.0
            for defend_type in types:
                multiplier *= chart.get(defend_type, 1.0)
            if multiplier != 1.0:
                effectiveness[attack_type] = multiplier
        return effectiveness

    # ---- 构建 ------------------------------------------------------------
    def build_move(self, name, pct=None):
        key = (name or "").lower().replace(" ", "-")
        info = self.db.get_move(key) or {}
        return Move(
            name=info.get("name", name) or name,
            name_zh=info.get("name_zh", ""),
            power=info.get("power"), accuracy=info.get("accuracy"),
            category=info.get("category", ""), type=info.get("type", ""),
            priority=info.get("priority", 0),
            short_effect=info.get("short_effect", ""),
            short_effect_zh=info.get("short_effect_zh", ""),
            ailment=info.get("ailment", "none"),
            ailment_chance=info.get("ailment_chance", 0),
            flinch_chance=info.get("flinch_chance", 0),
            stat_changes=info.get("stat_changes", []),
            pct=pct,
            pp=info.get("pp"),
        )

    def build_ability(self, name, pct=None):
        key = (name or "").lower().replace(" ", "-")
        info = self.db.get_ability(key) or {}
        return Ability(
            name=info.get("name", name) or name,
            name_zh=info.get("name_zh", ""),
            description=info.get("effect", ""),
            description_zh=info.get("effect_zh", ""),
            pct=pct,
        )

    def build_held_item(self, name, pct=None):
        key = (name or "").lower().replace(" ", "-")
        info = self.db.get_item(key) or {}
        return HeldItem(
            name=info.get("name", name) or name,
            name_zh=info.get("name_zh", ""),
            description=info.get("short_effect", ""),
            description_zh=info.get("short_effect_zh", ""),
            pct=pct,
        )

    def find_evo_forms(self, pokemon_name):
        out = []
        for poke in self.roster.get("pokemon", []):
            if poke.get("name") == pokemon_name:
                form = poke.get("form")
                if form and form in _EVOFORM_TYPES:
                    out.append(poke)
        return out

    def build_evo_form(self, evo_poke, base_pokemon, is_opponent=False,
                       shiny=False):
        slug = evo_poke.get("slug", "")
        lookup = "meganium-mega" if slug == "meganium-mega-nium" else slug
        db = self.db.get_pokemon(lookup) or {}
        base_stats = db.get("base_stats", {})
        types = db.get("types", [])
        abilities = db.get("abilities", [])
        ability_name = abilities[0] if abilities else ""

        if not is_opponent:
            natures = self.parse_nature_string(base_pokemon.nature)
            stats = {}
            for key in ("hp", "attack", "defense", "sp_atk", "sp_def", "speed"):
                base = base_stats.get(key, 0)
                ev = base_pokemon.evs.get(key, 0)
                nature = 1.0 if key == "hp" else natures.get(key, 1.0)
                stats[key] = self._calc_hp(base, ev) if key == "hp" \
                    else self._calc_stat(base, ev, nature)
        else:
            stats = self.calc_opponent_stats_range(base_stats)

        return EvoForm(
            slug_name=slug,
            form_name=evo_poke.get("form", ""),
            form_name_zh=db.get("name_zh", ""),
            base_stats=base_stats, stats=stats,
            ability=[self.build_ability(ability_name)] if ability_name else None,
            types=types,
            type_effectiveness=self.cal_effectiveness(types),
            sprite=_form_sprite_key(evo_poke, shiny),
        )

    def build_pokemon(self, detect_data, moves_data=None, stats_data=None,
                      language="zh"):
        """moves_data=None → 对手队伍（使用率补全）；否则我方（精确配置）。"""
        is_zh_input = (language == "zh")
        is_opponent = moves_data is None

        index = detect_data.get("id", 0) or 0
        pokemon_name = detect_data.get("name", "") or ""
        pokemon_slug = detect_data.get("slug", "") or ""
        sprite = detect_data.get("sprite_key", "")
        types = list(detect_data.get("types", []) or [])

        slug_key = pokemon_slug.lower().replace(" ", "-")
        info = self.db.get_pokemon(slug_key) or {}
        if not info and pokemon_name:
            info = self.db.get_pokemon(pokemon_name.lower().replace(" ", "-")) or {}

        base_stats = info.get("base_stats", {})
        name_zh = info.get("name_zh", "")
        if info.get("types"):
            types = info["types"]
        type_eff = self.cal_effectiveness(types)

        nature_en = []
        ev_list = []
        evs = {}

        if is_opponent:
            top_moves, top_items, top_abilities = self.read_pikalytics(
                pokemon_slug, pokemon_name)

            def pct_of(text):
                try:
                    return float(str(text).rstrip("%")) / 100.0
                except ValueError:
                    return None

            moves = [self.build_move(s, pct=pct_of(p)) for s, p in top_moves]
            abilities = [self.build_ability(s, pct=pct_of(p)) for s, p in top_abilities]
            held_items = [self.build_held_item(s, pct=pct_of(p)) for s, p in top_items]
            ability = abilities if abilities else ""
            held_item = held_items if held_items else ""
            nickname = ""
            stats = self.calc_opponent_stats_range(base_stats)
            nature = ""
            usage = self.read_pokechamdb(pokemon_slug, pokemon_name)
            nature_en = usage.get("natures", [])
            ev_list = usage.get("evs", [])
            if ev_list:
                stat_map = {"hp": "hp", "atk": "attack", "def": "defense",
                            "spA": "sp_atk", "spD": "sp_def", "spe": "speed"}
                evs = {stat_map[k]: v for k, v in ev_list[0].items()
                       if k in stat_map}
        else:
            nickname = moves_data.get("nickname", "")
            moves_list = moves_data.get("moves", [])
            ability_input = moves_data.get("ability", "")
            held_item_input = moves_data.get("held_item", "")

            stats = (stats_data or {}).get("stats", {}) or {}
            ev_reads = (stats_data or {}).get("evs") or {}

            if stats and base_stats:
                nature, evs, warnings = self.infer_nature_and_evs(
                    base_stats, stats, ev_reads)
                for w in warnings:
                    print("  [%s] 性格/EV 核算: %s" % (pokemon_slug, w))
            else:
                nature = (stats_data or {}).get("nature", "") if stats_data else ""
                evs = {k: int(v) for k, v in ev_reads.items()
                       if isinstance(v, (int, float))}

            if is_zh_input:
                ability_input = self.db.ability_zh_to_en(ability_input)
                held_item_input = self.db.item_zh_to_en(held_item_input)

            moves = []
            for move_name in moves_list:
                move_en = self.db.move_zh_to_en(move_name) if is_zh_input else move_name
                moves.append(self.build_move(move_en))
            ability = [self.build_ability(ability_input)]
            held_item = [self.build_held_item(held_item_input)]

        pokemon = Pokemon(
            nickname=nickname, name=pokemon_name, name_zh=name_zh,
            index=index, slug=pokemon_slug,
            ability=ability, held_item=held_item,
            stats=stats, base_stats=base_stats, nature=nature,
            nature_en=nature_en, evs=evs, evList=ev_list,
            types=types, moves=moves,
            type_effectiveness=type_eff, sprite=sprite,
        )

        # 闪光形态：识别侧已判出 is_shiny，切 Mega 等形态时立绘也要跟着换闪光版
        is_shiny = bool(detect_data.get("is_shiny")) \
            or "champions_shiny" in str(sprite or "")
        for evo_poke in self.find_evo_forms(pokemon_name):
            evo = self.build_evo_form(evo_poke, pokemon, is_opponent=is_opponent,
                                      shiny=is_shiny)
            if evo:
                pokemon.evoforms.append(evo)
        return pokemon
