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
      demo: { type: "string", enum: papers, description: "The paper to reproduce" },
      mode: { type: "string", enum: ["step", "auto"], description: "step asks a person before each run; auto does not" },
    },
    required: ["demo", "mode"],
  },
  status: {
    agents: ["lead", "reader", "fixer", "reporter"],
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
    agents: ["reader", "fixer"],
    description: "Read part of a file in the paper's repo. Without a path, lists the files.",
    properties: { path: text("Path inside the repo, such as README.md"), start_line: { type: "integer", minimum: 1 } },
  },
  search: {
    agents: ["reader", "fixer"],
    description: "Find lines in the paper's repo that contain some text.",
    properties: { text: text("Exact text to look for") },
    required: ["text"],
  },
  submit_environment: {
    agents: ["reader", "fixer"],
    description: "Set the Python version and packages. Fields you leave out keep their current value.",
    properties: {
      python: { type: "string", enum: ["3.8", "3.9", "3.10", "3.11", "3.12", "3.13"] },
      pip: list('Every pip package the code needs, such as ["torch", "numpy<2"]'),
      apt: list("Debian system packages, only if the code needs them"),
      env: { type: "object", additionalProperties: { type: "string" }, description: "Environment variables, rarely needed" },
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

    for (const [name, tool] of Object.entries(describe(papers))) {
      const make = (agent: string) => {
        const allowed = tool.agents.includes(agent);
        // A sub-agent only gets tools its caller also had when it was spawned. So the lead must be offered
        // all nine, and the ones that are not its job refuse to run.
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
          async execute(id: string, params: unknown, signal?: AbortSignal) {
            if (!allowed) return reply({ ...(await harness("brief", {}, signal)), status: "error", problems: [`only the ${only} can do this`] });
            await answers.get(id); // The approval must be on disk before the harness looks for it.
            answers.delete(id);
            return reply(await harness(name === "status" && agent === "lead" ? "brief" : name, params, signal));
          },
        };
      };
      api.registerTool((context) => make(context.agentId ?? "") as never, { name: `repro_${name}` });
    }

    // A small model sometimes ends its turn with its step still open: the lead when an agent comes back with
    // bad news, the fixer when it has only described a fix. It is then sent on, once for each step.
    const working = new Set<string>(); // sub-agents that have not come back
    let onCase = false; // the lead's turn is about a case, not some other question from the user
    let unasked = false; // a question reached nobody, so the lead has to stop and say so
    let reminded = false; // the lead was told that it had not answered
    const agents = ["reader", "fixer", "reporter"];
    const openStep = async () => {
      const now = await harness("brief", {});
      // The agent whose turn it is, or a step of the lead's own: attempt, verify, done.
      return { owner: now.next === "report" ? "reporter" : now.next, do: now.do, key: `${now.case} ${now.next} ${now.attempts}` };
    };
    api.on("subagent_spawned", (event) => {
      working.add(event.childSessionKey);
      onCase = true;
    });
    api.on("subagent_ended", (event) => void working.delete(event.targetSessionKey));

    // In Telegram, OpenClaw offers NO_REPLY to an agent that has nothing to say. It sends nothing, so a small model that
    // picks it leaves the user without an answer, or without the verdict.
    const isSilent = (messages: unknown[] = []) => {
      const last = (messages as { role?: string; content?: unknown }[]).findLast((m) => m?.role === "assistant");
      const parts = Array.isArray(last?.content) ? last.content : [{ type: "text", text: last?.content }];
      return parts.filter((p) => p?.type === "text").map((p) => p.text ?? "").join("").trim().toUpperCase() === "NO_REPLY";
    };
    const whatTheLeadMissed = async (silent: boolean, runId?: string) => {
      if (unasked || !(onCase || silent)) return;
      const step = await openStep();
      // An agent still counts as working while the lead gets its result, so that only matters if the step is an agent's.
      if (working.size && agents.includes(step.owner)) return;
      if (onCase && step.owner && step.owner !== "done") return { text: `This case is not finished. ${step.do}`, key: step.key };
      if (!silent || reminded) return; // A second silence is taken as meant.
      const text =
        "The user got no answer, because NO_REPLY sends nothing. If their last message asks for a paper, call repro_start now. " +
        "If a case has its verdict, tell them the verdict. Otherwise, answer them.";
      return { text, key: `silent ${runId ?? Date.now()}` };
    };

    // First try to keep the turn going. OpenClaw only does that for an agent that has changed nothing in this turn.
    api.on("before_agent_finalize", async (event, context) => {
      const revise = (instruction: string, idempotencyKey: string) =>
        ({ action: "revise" as const, reason: "This is not finished.", retry: { instruction, idempotencyKey } });
      if (context.agentId === "lead") {
        const silent = event.lastAssistantMessage?.trim().toUpperCase() === "NO_REPLY" || isSilent(event.messages);
        const missed = await whatTheLeadMissed(silent, event.runId);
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
      const silent = isSilent(event.messages);
      const missed = await whatTheLeadMissed(silent, event.runId);
      reminded = silent;
      if (!missed) return;
      onCase = false; // The next call for the case sets it again.
      const receipt = api.runtime.system.enqueueSessionEvent(missed.text, { ...session, expectedTarget, idempotencyKey: missed.key });
      const failed = (err: unknown) => api.logger.warn(`could not send the lead on: ${err}`);
      receipt.settled.catch(failed);
      const accepted = await receipt.accepted;
      if (!accepted.ok) failed(accepted.error);
    });

    api.on("before_tool_call", async (event, context) => {
      if (context.agentId === "lead" && event.toolName.startsWith("repro_")) onCase = true;
      if (event.toolName !== "repro_attempt" && event.toolName !== "repro_verify") return;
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
