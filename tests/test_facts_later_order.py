from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

from selfgraph import Extraction, KuzuStore, SelfGraph, SQLiteStore, preference_id, relation_id
from selfgraph._serde import json_iso, now

CASES = json.loads((Path(__file__).parent / "fixtures" / "facts_later_cases.json").read_text(encoding="utf-8"))
ONE_CITY = {
    "entities": [{"name": "Team"}, {"name": "City"}],
    "relations": [{"type": "LEADS_TO", "from": {"types": ["Team"], "max_count": 1}}],
}
LATEST = {"schema": ONE_CITY, "contradiction": "supersede"}


def stated(text: list[str], mark: str | None = None) -> Extraction:
    """The facts of a text of the shared cases, dated with the mark when there is one."""
    facts: dict[str, list[dict]] = {"entities": [], "relations": [], "preferences": []}
    aliases = [line[6:] for line in text if line.startswith("alias ")]
    for line in text[: len(text) - len(aliases)]:
        said, _, day = line.partition(" @ ")
        date = {"event_time": mark or day or None}
        start, _, rest = said.partition(" ")
        type, _, end = rest.partition(" ")
        if type:
            facts["relations"].append({"from_entity": start, "type": type, "to_entity": end, **date})
        else:
            ends = {"subject_entity": "person:ann", "key": "food", "value_entity": "food:rice"}
            facts["preferences"].append({**ends, "stance": start, **date})
        for eid in (start, end) if type else ("person:ann", "food:rice"):
            kind, name = eid.split(":")
            facts["entities"].append({"type": kind, "name": name, "aliases": aliases if name == "ann" else []})
    return Extraction.model_validate(facts)


async def by_hand(graph: SelfGraph, what: str, text: list[str], mark: str) -> None:
    """Write the facts of a text without a source or with the date of the mark, or delete or end its first fact."""
    first = text[0].split(" @ ")[0].split()
    if what == "hand":
        await graph.insert.facts(stated(text))
    elif what == "dated":
        await graph.insert.facts(stated(text, mark), source_id="dated")
    elif len(first) > 1:
        await (graph.relations.end if what == "end" else graph.relations.delete)(relation_id(*first))
    else:
        await graph.preferences.delete(preference_id("person:ann", first[0], "food", "food:rice"))


async def play(case: str, steps: list[str], late: bool, lost: set[int]) -> tuple | None:
    """Run the steps with or without facts="later" and list the current facts, or None when a step cannot run.

    A late run adds the saves whose text was replaced, retired, or erased while it waited, and so never had facts.
    """
    texts, mark, said = CASES[case]["texts"], json_iso(now()), {}

    class Reads:
        async def extract(self, document):
            return stated(texts[document.text.split()[-1]])

    options = LATEST if CASES[case].get("supersede") else {}
    async with SelfGraph(SQLiteStore(":memory:"), extractor=Reads(), **options) as graph:
        for i, step in enumerate(steps):
            source, _, what = step.partition(" ")
            if what[:1] != said.setdefault(source, [""])[0]:
                if late and source in {row.source_id for row in await graph.insert.waiting()}:
                    lost.update(said[source][1:])
                said[source] = [what[:1]]
            said[source].append(i)
            if step.startswith("build"):
                if late:
                    await finish(graph, 1 if step == "build1" else None)
            elif step == "mark":
                mark = json_iso(now())
            elif source in ("hand", "dated", "delete", "end"):
                await by_hand(graph, source, texts[what], mark)
            elif what in ("retire", "erase"):
                if await graph.sources.get(source) is None:
                    return None
                await getattr(graph.sources, what)(source)
            else:
                facts = {} if not late and i in lost else "later" if late and what.endswith("later") else None
                await graph.insert.text(f"text {what[0]}", source_id=source, facts=facts, replace_source=True)
        waiting = [row.source_version for row in await graph.insert.waiting()][-1:]
        saved = [await graph.store.get_node(graph.namespace, "SourceVersion", version) for version in waiting]
        await finish(graph, None)
        found = await facts_of(graph)
        await graph.store.upsert_nodes(graph.namespace, "SourceVersion", [(row["id"], row) for row in saved])
        await finish(graph, None)
        assert await facts_of(graph) == found, f"a build stopped at its end and repeated changes {case}: {steps}"
        return found[0]


async def facts_of(graph: SelfGraph) -> tuple:
    """The current facts, their source counts, and the aliases, and how many versions of relations are stored."""
    relations = sorted((r.id, r.source_count) for r in (await graph.relations.list()).items)
    ann = await graph.store.get_node(graph.namespace, "Entity", "person:ann") or {}
    aliases = [sorted(ann.get("aliases") or []), ann.get("source_aliases_json")]
    current = relations, sorted(p.id for p in (await graph.preferences.list("person:ann")).items), aliases
    counts = await graph.store.count_edge_versions_in_ns(graph.namespace)
    return current, sum(count for (start, end, _), count in counts.items() if start == end)


async def finish(graph: SelfGraph, limit: int | None) -> None:
    for saved in (await graph.insert.waiting())[:limit]:
        version = await graph.store.get_node(graph.namespace, "Chunk", f"{saved.source_version}:chunk:0")
        await graph.insert.text(version["text"], source_id=saved.source_id)


def standing(steps: list[str]) -> list[str]:
    """The last text of each source, in the order they were said, for steps where a withdrawn text left its date."""
    said: dict[str, str] = {}
    for source, _, what in (step.partition(" ") for step in steps):
        if what and said.get(source) != what[0]:
            said.pop(source, None)
            if what not in ("retire", "erase"):
                said[source] = what[0]
    return [f"{source} {text}" for source, text in said.items()]


def test_random_orders_and_known_ones_give_the_facts_of_normal_inserts():
    rng = random.Random(5)
    texts = ("A later", "A", "B later", "B", "retire", "erase")
    moves = [*(f"{s} {what}" for s in "xyz" for what in texts), "build", "build1"]

    async def differ(case: str, steps: list[str]) -> bool | None:
        late = await play(case, steps, True, lost := set())
        if (normal := await play(case, steps, False, lost)) is None or late == normal:
            return None if normal is None else False
        return "mark" in steps or late != await play(case, standing(steps), False, set())

    async def main():
        wrong = [
            (case, steps)
            for case, row in CASES.items()
            for steps in row["steps"]
            if await differ(case, steps.split(" > ")) is not False
        ]
        for case in ("shared", "shared, supersede", "shared, one dated", "aliases", "stance"):
            checked = 0
            while checked < 40:
                steps = [rng.choice(moves) for _ in range(rng.randint(3, 7))]
                if any(step.endswith("later") for step in steps) and (found := await differ(case, steps)) is not None:
                    checked += 1
                    wrong += [(case, " > ".join(steps))] if found else []
        assert wrong == []

    asyncio.run(main())


class City:
    async def extract(self, document):
        city, _, day = document.text.partition(" @ ")
        return stated([f"team:core LEADS_TO city:{city.lower()}" + (f" @ {day}" if day else "")])


def test_the_judge_never_retires_a_fact_stated_after_the_save():
    class Judge:
        async def generate(self, *, system, user, output):
            return output(retired=[1])

    async def cities(*steps: str) -> list[str]:
        options = {"extractor": City(), "llm": Judge(), "contradiction": "llm"}
        async with SelfGraph(SQLiteStore(":memory:"), **options) as graph:
            for step in steps:
                source, _, text = step.partition(" ")
                if source == "hand":
                    await graph.insert.facts(await City().extract(type("Text", (), {"text": text})))
                else:
                    facts = "later" if text.endswith(" later") else None
                    await graph.insert.text(text.removesuffix(" later"), source_id=source, facts=facts)
            await finish(graph, None)
            return sorted(r.to_entity.removeprefix("city:") for r in (await graph.relations.list()).items)

    async def main():
        assert await cities("x Oslo later", "y Rome") == ["oslo", "rome"]
        assert await cities("x Oslo later", "hand Rome") == ["oslo", "rome"]
        assert await cities("x Oslo @ 2024-07-01 later", "y Rome @ 2024-06-01") == ["oslo", "rome"]
        assert await cities("y Rome", "x Oslo later") == ["oslo"]
        assert await cities("z Oslo", "x Oslo later", "y Rome") == ["rome"]

    asyncio.run(main())


def test_a_text_saved_again_does_not_bring_back_a_fact_that_ended_meanwhile():
    async def main():
        async with SelfGraph(SQLiteStore(":memory:"), extractor=City(), **LATEST) as graph:
            await graph.insert.text("Oslo", source_id="x")
            await graph.insert.text("Rome", source_id="y")
            for replace in (False, True):
                await graph.insert.text("Oslo", source_id="x", facts="later", force=True, replace_source=replace)
                await finish(graph, None)
                assert [r.to_entity for r in (await graph.relations.list()).items] == ["city:rome"]

    asyncio.run(main())


def test_a_dated_fact_that_lost_gets_no_second_version_when_its_write_stops_and_repeats():
    pytest.importorskip("kuzu")
    writes = ("upsert_node", "upsert_nodes", "create_edges", "update_current_edge")

    async def versions(stop: int) -> tuple[int, int]:
        store, done = KuzuStore(":memory:"), 0
        async with SelfGraph(store, extractor=City(), **LATEST) as graph:
            await graph.insert.text("Rome @ 2024-06-01", source_id="x")
            await graph.insert.text("Oslo @ 2024-07-01", source_id="x", replace_source=True)
            await graph.insert.text("Oslo @ 2024-01-01", source_id="y", facts="later")

            def stopping(write):
                async def run(*args, **kwargs):
                    nonlocal done
                    done += 1
                    if done == stop:
                        raise RuntimeError("stopped")
                    return await write(*args, **kwargs)

                return run

            with pytest.MonkeyPatch.context() as patch:
                for name in writes:
                    patch.setattr(store, name, stopping(getattr(store, name)))
                try:
                    await finish(graph, None)
                except RuntimeError:
                    pass
            await finish(graph, None)
            oslo = relation_id("team:core", "LEADS_TO", "city:oslo")
            return len(await store.list_edge_versions(graph.namespace, oslo)), done

    async def main():
        kept, writes = await versions(0)
        assert (kept, writes > 10) == (2, True)
        assert [stop for stop in range(1, writes + 1) if (await versions(stop))[0] > 2] == []

    asyncio.run(main())
