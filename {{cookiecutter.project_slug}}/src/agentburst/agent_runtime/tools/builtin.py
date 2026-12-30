"""Tools of the platform itself."""

from __future__ import annotations
#% if cookiecutter.rag

from typing import Any
#% endif

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

#% if cookiecutter.web_search != "none"
from agentburst.adapters.web import Web
#% endif
from agentburst.agent_runtime.tools.base import Registry, to_json
#% if cookiecutter.rag
from agentburst.application.knowledge import KnowledgeService
#% endif
from agentburst.application.messages import ConversationMessages
from agentburst.application.ports import RunContext, UowFactory
from agentburst.application.recall import RecallService
from agentburst.domain.models import Memory

#% if cookiecutter.rag


def register_knowledge(tools: Registry, knowledge: KnowledgeService) -> None:
    @tools.add()
    @tool
    async def search_knowledge(query: str, runtime: ToolRuntime[RunContext], knowledge_base: str | None = None, filter: dict[str, Any] | None = None) -> str:
        """Search the organisation's documents. Name the source in the answer.

        Every knowledge base is searched unless `knowledge_base` names one; a result says which it is from.
        `filter` works with the fields named beside the knowledge bases, such as {"year": {"gte": 2025}, "kind": ["price", "offer"]}.
        A field takes a value, a list of which one is enough, or gt, gte, lt, lte, not and prefix.
        """
        run = runtime.context
        names = await knowledge.named(list(run.knowledge_base_ids), run.groups)
        chosen = [id for id, name in names.items() if knowledge_base is None or knowledge_base in (id, name)]
        if knowledge_base is not None and not chosen:
            return to_json({"message": "there is no such knowledge base", "available": sorted(names.values())})
        how = dict(run.knowledge)
        always, fields = how.pop("filter", None) or {}, how.pop("filter_fields", None) or []
        if unknown := sorted(set(filter or {}) - set(fields)):
            return to_json({"message": f"it cannot be filtered by {', '.join(unknown)}", "possible": fields})
        hits = await knowledge.search(chosen, query, choice=how, filters=[always, filter or {}], groups=run.groups)
        return to_json(
            [{"source": h.source, "knowledge_base": names[h.knowledge_base_id], "document_id": h.document_id, "text": h.text, **({"metadata": h.metadata} if h.metadata else {})}
                for h in hits
            ]
            or {"message": "nothing was found"}
        )
#% endif


def register_memory(tools: Registry, uow_factory: UowFactory, most: int, recall: RecallService) -> None:
    @tools.add()
    @tool
    async def save_memory(text: str, runtime: ToolRuntime[RunContext]) -> str:
        """Remember a lasting preference the user asked you to keep. Never store passwords or codes."""
        ctx = runtime.context
        async with uow_factory() as uow:
            saved = await uow.memories.find(limit=most, user_id=ctx.user_id)
            if len(saved) >= most:
                return "The memory is full; the user can delete entries."
            if all(x.text != text for x in saved):
                await uow.memories.add(Memory(ctx.user_id, text[:500]))
                await uow.commit()
        return "Saved."

    @tools.add()
    @tool
    async def forget_memory(text: str, runtime: ToolRuntime[RunContext]) -> str:
        """Remove a note you were given, when the user asks you to forget it. `text` is the note, word for word."""
        async with uow_factory() as uow:
            saved = await uow.memories.find(limit=most, user_id=runtime.context.user_id)
            gone = [x.id for x in saved if x.text.strip() == text.strip()]
            if not gone:
                return "There is no such note."
            await uow.memories.delete(id=gone)
            await uow.commit()
        return "Forgotten."

    @tools.add()
    @tool
    async def search_conversations(query: str, runtime: ToolRuntime[RunContext]) -> str:
        """Search the user's earlier conversations with you, when they refer to one or an earlier answer would help."""
        run = runtime.context
        return to_json(await recall.search(run.user_id, query, run.thread_id) or {"message": "nothing was found"})

    @tools.add()
    @tool
    async def read_conversation(conversation_id: str, runtime: ToolRuntime[RunContext]) -> str:
        """Read an earlier conversation that search_conversations found."""
        return to_json(await recall.read(runtime.context.user_id, conversation_id) or {"message": "nothing was found"})


def register_messages(tools: Registry, messages: ConversationMessages) -> None:
    @tools.add()
    @tool
    async def list_conversations(runtime: ToolRuntime[RunContext]) -> str:
        """List the user's other conversations that you can write to, with their status."""
        return to_json(await messages.others(runtime.context) or {"message": "there are no others"})

    @tools.add()
    @tool
    async def send_to_conversation(conversation_id: str, text: str, runtime: ToolRuntime[RunContext]) -> str:
        """Write to the agent of another conversation of the same user, to pass on a result or ask for one. It does not
        see this conversation, so say everything it needs. An answer arrives here as a new message, not as a result."""
        return await messages.send(runtime.context, runtime.tool_call_id or "", conversation_id, text)


def register_questions(tools: Registry) -> None:
    @tools.add()
    @tool
    async def ask_user(question: str, options: list[str] | None = None) -> str:
        """Ask the user something you need to know to go on, one question at a time. Offer `options` when there
        are a few likely answers. The user may always answer in their own words."""
        raise RuntimeError("answered by the user, see runtime.py")  # the run pauses before it gets here
#% if cookiecutter.web_search != "none"


def register_web(tools: Registry, web: Web) -> None:
    @tools.add()
    @tool
    async def web_search(query: str) -> str:
        """Search the web. Returns titles, addresses and short extracts; open the best ones with fetch_page."""
        return to_json(await web.search(query, 8) or {"message": "nothing was found"})

    @tools.add()
    @tool
    async def fetch_page(url: str) -> str:
        """Read the text of a public web page. Name the address as the source when you use it."""
        return to_json(await web.read(url))
#% endif
