/** What users read about each tool. A tool without an entry still works: its own name and arguments are shown. */
type Text = {
  /** While it runs. `null` hides the step. */
  step: string | null;
  /** On the approval card. */
  title?: string;
  approve?: string;
  args?: Record<string, string>;
};

const TOOLS: Record<string, Text> = {
  hello_world: { step: "Greeting" },
  send_message: { step: "Preparing the message", title: "Send a message", approve: "Send the message", args: { to: "To", text: "Message" } },
  search_knowledge: { step: "Searching the knowledge base" },
  ask_user: { step: "Preparing a question for you" },
  web_search: { step: "Searching the web" },
  fetch_page: { step: "Reading a page" },
  save_memory: { step: "Noting your preference" },
  save_episode: { step: "Noting how this ended" },
  save_procedure: { step: "Noting how you want this done" },
  forget_memory: { step: "Forgetting a note" },
  search_conversations: { step: "Searching your earlier conversations" },
  read_conversation: { step: "Reading an earlier conversation" },
  // built into the agent
  task: { step: null }, // handing work to a subagent means nothing to a user
  write_todos: { step: "Planning" },
  execute: { step: "Running a command", title: "Run a command", approve: "Run the command", args: { command: "Command" } },
  eval: { step: "Calculating" },
  run_python: { step: "Calculating" },
  write_file: { step: "Writing a file", title: "Write a file", approve: "Write the file", args: { file_path: "File", content: "Content" } },
  edit_file: { step: "Editing a file", title: "Edit a file", approve: "Change the file", args: { file_path: "File", old_string: "Old text", new_string: "New text" } },
};
for (const name of ["ls", "read_file", "glob", "grep"]) TOOLS[name] = { step: "Looking at files" };

export const stepLabel = (tool: string): string | null => (tool in TOOLS ? TOOLS[tool]!.step : "Looking something up");

const show = (v: unknown) => (typeof v === "string" ? v : typeof v === "boolean" ? (v ? "Yes" : "No") : v === null || v === undefined ? "" : JSON.stringify(v));
const readable = (name: string) => name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

/** Every argument the tool will receive is shown, also ones this page has no words for. */
export function describe(tool: string, args: Record<string, unknown>): { title: string; approve: string; rows: [string, string][] } {
  const text = TOOLS[tool];
  const known = Object.keys(text?.args ?? {});
  const order = (name: string) => (known.includes(name) ? known.indexOf(name) : known.length);
  return {
    title: text?.title ?? readable(tool),
    approve: text?.approve ?? "Approve",
    rows: Object.keys(args)
      .filter((k) => show(args[k]))
      .sort((a, b) => order(a) - order(b))
      .map((k) => [text?.args?.[k] ?? readable(k), show(args[k])]),
  };
}
