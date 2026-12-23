// A thin layer between OpenClaw and the Python harness. All rules live in the harness, which
// refuses unapproved steps by itself; this file only shows the question and passes on the answer.
import { spawn } from "node:child_process";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

const text = (description: string) => ({ type: "string", description });
const list = (description: string) => ({ type: "array", items: { type: "string" }, description });

type Tool = { agents: string[]; description: string; properties?: Record<string, object>; required?: string[] };

const describe = (papers: string[]): Record<string, Tool> => ({
  start: {
    agents: ["lead"],
    description: "Open a case for one paper. Checks first whether this machine can run it.",
    properties: {
      paper: text(
        `The link from the user's message, copied exactly: GitHub, arXiv, or a page about an arXiv paper. Both if they sent two. Only these papers also work by name: ${papers.join(", ")}`,
      ),
      mode: { type: "string", enum: ["step", "auto"], description: "step asks a person before each run; auto does not" },
      wanted: text("Only if the user named a result, number or command to check: their words, copied exactly"),
    },
    required: ["paper", "mode"],
  },
  confirm: {
    agents: ["lead"],
    description: "Ask the user whether the result that the scout found is the right one to check. Then it is frozen.",
  },
  status: {
    agents: ["lead", "scout", "reader", "fixer", "reporter"],
    description: "Where the case stands and the next step to take.",
  },
  attempt: {
    agents: ["lead"],
    description: "Build the environment and run the paper's command once. Can take many minutes.",
  },
  verify: {
    agents: ["lead"],
    description: "Final offline check that issues the verdict. Only after a successful attempt.",
  },
  read: {
    agents: ["scout", "reader", "fixer"],
    description: "Read part of a file in the paper's repo. Without a path, lists the files.",
    properties: { path: text("Path inside the repo, such as README.md"), start_line: { type: "integer", minimum: 1 } },
  },
  search: {
    agents: ["scout", "reader", "fixer"],
    description: "Find lines in the paper's repo that contain some text.",
    properties: { text: text("Exact text to look for") },
    required: ["text"],
  },
  submit_claim: {
    agents: ["scout"],
    description: "Submit the one result to check. Everything is compared with the repo and the paper.",
    properties: {
      command: text("The command that prints the result, copied from the README, with real values instead of placeholders"),
      value: text("The number that the authors report for this command, such as 81.5"),
      quote: text("The whole line of the README or paper that has this number, copied exactly"),
      label: text("The words that the code prints right before the number, such as 'Test accuracy:'"),
      not_found: text("Only if no result can be checked: why, in one sentence. Then leave the other fields out"),
    },
  },
  submit_environment: {
    agents: ["reader", "fixer"],
    description: "Set the Python version and packages. Fields you leave out keep their current value.",
    properties: {
      python: { type: "string", enum: ["3.8", "3.9", "3.10", "3.11", "3.12", "3.13"] },
      pip: list('Every pip package the code needs, such as ["torch", "numpy<2"]'),
      apt: list("Debian system packages, only if the code needs them"),
      env: { type: "object", additionalProperties: { type: "string" }, description: "Environment variables, only if the code needs them, such as {\"DATA_DIR\": \"/work/data\"}. The repo is at /work. Those set before stay" },
    },
  },
  submit_edit: {
    agents: ["fixer"],
    description: "Propose one change to a file in the paper's repo.",
    properties: {
      path: text("File to change"),
      old: text("Text to replace, copied exactly from the file. It must appear only once"),
      new: text("Text to put in its place"),
    },
    required: ["path", "old", "new"],
  },
  submit_report: {
    agents: ["reporter"],
    description: "Save the explanation for the final report. The harness adds the numbers and the verdict.",
    properties: { text: text("Plain sentences about what was wrong and what fixed it") },
    required: ["text"],
  },
});

export default definePluginEntry({
  id: "paper-reproducer",
  name: "Paper Reproducer",
  description: "Repair and run a paper's code, then let a script issue the verdict.",
  register(api) {
    // OpenClaw loads a copy of this file from elsewhere, so the project folder comes from the config.
    const { root, python = "python3" } = api.pluginConfig as { root: string; python?: string };
    const papers = readdirSync(join(root, "demos")).filter((f) => f.endsWith(".json")).map((f) => f.slice(0, -5)).sort();
    const answers = new Map<string, Promise<unknown>>();

    const harness = (name: string, params: unknown, signal?: AbortSignal) =>
      new Promise<any>((resolve, reject) => {
        const child = spawn(python, ["-m", "repro", "tool", name], {
          env: { ...process.env, PYTHONPATH: join(root, "harness") },
          signal,
        });
        let out = "", err = "";
        child.stdout.on("data", (chunk) => (out += chunk));
        child.stderr.on("data", (chunk) => (err += chunk));
        child.on("error", reject);
        child.on("close", (code) => {
          if (code === 0) resolve(JSON.parse(out));
          else reject(new Error(`the harness stopped with code ${code}: ${err.trim().slice(-600)}`));
        });
        child.stdin.end(JSON.stringify(params ?? {}));
      });

    const reply = (result: unknown) => ({ content: [{ type: "text", text: JSON.stringify(result, null, 1) }], details: { result } });

    // What the user has written since the last case was opened, by session, because /new starts one in the same chat. When a small
    // model passed on "3.07 on Nottingham, the command is ...", only the command arrived. So the harness gets the words themselves.
    const said = new Map<string, { words: string[]; used: boolean }>();
    api.on("before_agent_run", (event, context) => {
      if (context.agentId !== "lead" || (context.inputProvenance?.kind ?? "external_user") !== "external_user") return;
      const session = context.sessionId ?? "";
      const chat = said.get(session);
      said.set(session, { words: [...(chat && !chat.used ? chat.words : []), event.prompt], used: false });
    });

    for (const [name, tool] of Object.entries(describe(papers))) {
      const make = (agent: string, session: string) => {
        const allowed = tool.agents.includes(agent);
        // A sub-agent only gets tools its caller also had when it was spawned. So the lead must be offered
        // all of them, and the ones that are not its job refuse to run.
        if (!allowed && agent !== "lead") return null;
        const only = tool.agents.join(" or ");
        return {
          name: `repro_${name}`,
          label: `repro ${name.replace("_", " ")}`,
          description: allowed ? tool.description : `Not for you. Only the ${only} can call this.`,
          parameters: {
            type: "object",
            additionalProperties: !allowed,
            properties: allowed ? tool.properties ?? {} : {},
            required: allowed ? tool.required ?? [] : [],
          },
          async execute(id: string, params: unknown, signal?: AbortSignal, onUpdate?: (partial: ReturnType<typeof reply>) => void) {
            // OpenClaw takes a tool that is silent for 15 minutes for a stuck one, and stops the turn. One run of a paper may take 30.
            const alive = setInterval(() => onUpdate?.(reply("still running")), 60_000);
            try {
              if (!allowed) return reply({ ...(await harness("brief", {}, signal)), status: "error", problems: [`only the ${only} can do this`] });
              await answers.get(id); // The approval must be on disk before the harness looks for it.
              answers.delete(id);
              // For the lead, this answers only when no run is going on, so there is nothing for it to ask twice.
              if (name === "status" && agent === "lead") return reply(await harness("brief", { wait: true }, signal));
              if (name === "start") {
                const chat = said.get(session);
                const asked = !chat?.used;
                if (chat) chat.used = true;
                const opened = await harness("start", { ...(params as object), said: chat?.words.join("\n") ?? "", asked }, signal);
                // No case was opened, so what the user wrote still counts when they send a better link.
                if (chat && asked && ["rejected", "error"].includes(opened.status)) chat.used = false;
                return reply(opened);
              }
              return reply(await harness(name, params, signal));
            } finally {
              clearInterval(alive);
            }
          },
        };
      };
      api.registerTool((context) => make(context.agentId ?? "", context.sessionId ?? "") as never, { name: `repro_${name}` });
    }

    // A small model sometimes ends its turn with its step still open: the lead when an agent comes back with
    // bad news, the fixer when it has only described a fix. It is then sent on, once for each step and agent.
    const working = new Set<string>(); // sub-agents that have not come back
    let onCase = false; // the lead's turn is about a case, not some other question from the user
    let ended = 0; // sub-agents that came back, so that the lead is sent on after each one
    let unasked = false; // a question reached nobody, so the lead has to stop and say so
    let reminded = false; // the lead was told that it had not answered
    let told = ""; // the case whose verdict the user has heard
    const agents = ["scout", "reader", "fixer", "reporter"];
    const openStep = async () => {
      const now = await harness("brief", {});
      // The agent whose turn it is, or a step of the lead's own: confirm, attempt, verify, done.
      const owner = now.next === "report" ? "reporter" : now.next;
      return { owner, do: now.do, mustSay: (now.must_say ?? []) as string[], key: `${now.case} ${now.next} ${now.attempts} ${ended}` };
    };
    api.on("subagent_spawned", (event) => {
      working.add(event.childSessionKey);
      onCase = true;
    });
    api.on("subagent_ended", async (event) => {
      working.delete(event.targetSessionKey);
      // OpenClaw stops an agent that makes the same call 20 times, and then only says "failed". So every failure counts, or a stuck
      // agent would be sent out again without end. One that somebody stopped did nothing wrong.
      const outcome = event.outcome ?? "ok";
      if (["killed", "reset", "deleted"].includes(outcome)) return;
      ended += 1;
      await harness("ended", { agent: event.targetSessionKey.split(":")[1], outcome });
    });

    // OpenClaw offers NO_REPLY to an agent that has nothing to say, also when another agent comes back. It sends nothing, so a
    // small model that picks it leaves the user without an answer, or without the verdict.
    const lastWords = (messages: unknown[] = []) => {
      const last = (messages as { role?: string; content?: unknown }[]).findLast((m) => m?.role === "assistant");
      const parts = Array.isArray(last?.content) ? last.content : [{ type: "text", text: last?.content }];
      return parts.filter((p) => p?.type === "text").map((p) => p.text ?? "").join("").trim();
    };
    const whatTheLeadMissed = async (words: string, runId?: string) => {
      const silent = words.toUpperCase() === "NO_REPLY";
      if (unasked || !(onCase || silent)) return;
      const step = await openStep();
      // An agent still counts as working while the lead gets its result, so that only matters if the step is an agent's.
      if (working.size && agents.includes(step.owner)) return;
      if (step.owner === "wait") return; // Whoever started that run goes on with the case.
      if (onCase && step.owner && step.owner !== "done") return { text: `This case is not finished. ${step.do}`, key: step.key };
      // The user must get the verdict and the measured number, and not what a small model remembers of them. After that, they can
      // ask about anything.
      if (step.mustSay.every((part) => words.toLowerCase().includes(part.toLowerCase()))) told = step.key;
      if (onCase && !silent && told !== step.key) return { text: `What you told the user is not exact. ${step.do}`, key: `exact ${step.key}` };
      if (!silent || reminded) return; // A second silence is taken as meant.
      const text = onCase
        ? `NO_REPLY sends nothing. ${step.do}`
        : "NO_REPLY sends nothing, so the user got no answer. If their last message asks for a paper, call repro_start now. " +
          "If a case has its verdict, tell them the verdict. Otherwise, answer them.";
      return { text, key: `silent ${runId ?? Date.now()}` };
    };

    // First try to keep the turn going. OpenClaw only does that for an agent that has used no plugin tool in this turn, not
    // even one that only reads. The harness therefore also puts a reminder into what its tools answer.
    api.on("before_agent_finalize", async (event, context) => {
      const revise = (instruction: string, idempotencyKey: string) =>
        ({ action: "revise" as const, reason: "This is not finished.", retry: { instruction, idempotencyKey } });
      if (context.agentId === "lead") {
        const missed = await whatTheLeadMissed(event.lastAssistantMessage?.trim() || lastWords(event.messages), event.runId);
        return missed && revise(missed.text, missed.key);
      }
      if (!agents.includes(context.agentId ?? "")) return;
      const step = await openStep();
      if (step.owner !== context.agentId) return;
      return revise("Your part is not done, because nothing was submitted. Call repro_status and do what its `do` field says.", step.key);
    });

    // If the lead has changed something, or stops again, it gets a new turn. OpenClaw cannot ask for an approval in such
    // a turn, so in step mode the user may have to write "continue".
    api.on("agent_end", async (event, context) => {
      if (context.agentId !== "lead" || !context.sessionKey || !event.success) return;
      const session = { agentId: "lead", sessionKey: context.sessionKey };
      const expectedTarget = await api.runtime.system.captureSessionEventTarget(session.agentId, session.sessionKey);
      const words = lastWords(event.messages);
      const missed = await whatTheLeadMissed(words, event.runId);
      reminded = words.toUpperCase() === "NO_REPLY";
      if (!missed) return;
      onCase = false; // The next call for the case sets it again.
      // The chat shows this as if the user had typed it, so it says what it is. OpenClaw could hide it, but only with the answer to it.
      const note = `Automatic note to the lead agent. ${missed.text}`;
      const receipt = api.runtime.system.enqueueSessionEvent(note, { ...session, expectedTarget, idempotencyKey: missed.key });
      const failed = (err: unknown) => api.logger.warn(`could not send the lead on: ${err}`);
      receipt.settled.catch(failed);
      const accepted = await receipt.accepted;
      if (!accepted.ok) failed(accepted.error);
    });

    // A small model that is stuck reads the same lines again and again, up to 20 times.
    const lastRead = new Map<string, { call: string; times: number }>();
    const isStuck = (session: string, call: string) => {
      const before = lastRead.get(session);
      const times = before?.call === call ? before.times + 1 : 1;
      lastRead.set(session, { call, times });
      return times > 2;
    };

    api.on("before_tool_call", async (event, context) => {
      if (event.toolName === "repro_read" || event.toolName === "repro_search") {
        const stuck = isStuck(context.sessionKey ?? "", event.toolName + JSON.stringify(event.params));
        const blockReason = "You have this answer already, and it will not change. Call repro_status, and do what its `do` field says.";
        return stuck ? { block: true, blockReason } : undefined;
      }
      if (context.agentId === "lead" && event.toolName.startsWith("repro_")) onCase = true;
      if (!["repro_confirm", "repro_attempt", "repro_verify"].includes(event.toolName)) return;
      const gate = await harness("gate", { action: event.toolName.slice("repro_".length) });
      unasked = false;
      if (!gate) return;
      if (gate.status === "error") return { block: true, blockReason: gate.problems.join(" ") };
      const id = event.toolCallId;
      if (!id) return { block: true, blockReason: "this call cannot be tied to an approval" };
      return {
        requireApproval: {
          title: gate.title,
          description: gate.shown,
          severity: gate.edit ? "critical" : "warning",
          allowedDecisions: ["allow-once", "deny"],
          timeoutMs: 600_000,
          onResolution(answer) {
            // "cancelled" means nobody was asked, or the run was stopped. It must not count as an answer.
            const decision = { "allow-once": "allow", deny: "deny", timeout: "timeout" }[answer as string] ?? "cancelled";
            unasked = decision === "cancelled";
            const saved = harness("decide", { hash: gate.hash, decision });
            answers.set(id, saved);
            return saved.then(() => undefined);
          },
        },
      };
    });
  },
});
