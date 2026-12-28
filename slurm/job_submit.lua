local OWNER = tonumber("@UID@")
local HOME = "@HOME@"

local NO_VAL = 4294967294
local NO_VAL16 = 65534
local OVERHEAD = 15
local KNOWN = { T4 = true, L4 = true, G4 = true, A100 = true, H100 = true, CPU = true }

local function given(v)
  return v ~= nil and v ~= "" and v ~= NO_VAL and v ~= NO_VAL16
end

local function reject(text)
  slurm.log_user("colabq: %s", text)
  return slurm.ERROR
end

local function directives(script)
  local gpus, high_mem, retries = nil, 0, 0
  for line in string.gmatch(script, "[^\n]+") do
    line = string.gsub(line, "^%s+", "")
    if line ~= "" and string.sub(line, 1, 1) ~= "#" then break end
    if string.find(line, "^#COLAB%s") then
      line = string.gsub(line, "%s#.*$", "")
      local g = string.match(line, "%s%-%-gpu[%s=]+(%S+)")
      if g then gpus = string.upper(g) end
      if string.find(line, "%s%-%-high%-mem") then high_mem = 1 end
      local r = string.match(line, "%s%-%-retries[%s=]+(%d+)")
      if r then retries = tonumber(r) end
    end
  end
  return gpus, high_mem, retries
end

local function gpu_type(tres)
  local kind = nil
  for item in string.gmatch(tres or "", "[^,]+") do
    local rest = string.match(item, "gpu[:=]?(.*)$")
    if rest then
      local t, n = string.match(rest, "^([^:=]*)[:=](%d+)$")
      if not t then
        if string.find(rest, "^%d*$") then t, n = "", rest else t, n = rest, "1" end
      end
      if n ~= "" and tonumber(n) > 1 then return nil, true end
      if t ~= "" then kind = string.upper(t) end
    end
  end
  return kind, false
end

local function submit(d, uid)
  if uid ~= OWNER then
    return reject("only the owner of this Colab account can submit; "
      .. "Colab's terms do not allow sharing access to it")
  end
  if not d.script or d.script == "" then
    return reject("srun and salloc would run on this login VM. "
      .. "For a shell on a Colab GPU use: colabq shell --gpu a100 --time 1:00:00")
  end
  if (given(d.min_nodes) and d.min_nodes > 1) or (given(d.num_tasks) and d.num_tasks > 1) then
    return reject("a job gets one task on one Colab machine")
  end
  local dir = d.work_dir or ""
  if string.sub(dir, 1, #HOME + 1) ~= HOME .. "/" or #dir <= #HOME + 1 then
    return reject("submit from a project folder inside your home folder; "
      .. "the whole folder is copied to Colab")
  end

  local gpus, high_mem, retries = directives(d.script)
  if not gpus then
    for _, key in ipairs({ "tres_per_job", "tres_per_node", "tres_per_task", "tres_per_socket" }) do
      local kind, many = gpu_type(d[key])
      if many then return reject("Colab machines have one GPU; ask for one") end
      gpus = gpus or kind
    end
  end
  if not gpus then
    return reject("name a GPU, for example --gpus=a100:1 or #COLAB --gpu A100,L4")
  end
  for g in string.gmatch(gpus, "[^,]+") do
    if not KNOWN[g] then return reject("unknown GPU: " .. g) end
  end

  local minutes = given(d.time_limit) and d.time_limit or 60
  if minutes > 1440 then return reject("Colab sessions last 24 hours at most") end
  local ok = string.format("colab-ok:%s:%d:%d:%d:", gpus, minutes, high_mem, retries)
  local comment = d.comment or ""
  if string.sub(comment, 1, #ok) ~= ok then
    if string.sub(comment, 1, 9) == "colab-ok:" then
      return reject("the approved cost was for a different request. If you piped the "
        .. "script in, save it to a file and submit that")
    end
    return reject("the cost was not approved")
  end

  d.admin_comment = string.format("colab gpus=%s min=%d hm=%d retries=%d",
    gpus, minutes, high_mem, retries)
  d.comment = "waiting for a Colab machine"
  d.priority = 0
  d.requeue = 0
  d.time_limit = minutes + OVERHEAD
  d.script = '#!/bin/bash\nexec /usr/local/bin/colab-launch "$0" "$@"\n' .. d.script
  return slurm.SUCCESS
end

function slurm_job_submit(d, partitions, uid)
  local fine, result = pcall(submit, d, uid)
  if fine then return result end
  slurm.log_error("colabq: %s", tostring(result))
  return reject("internal error in job_submit.lua: " .. tostring(result))
end

function slurm_job_modify(d, job, partitions, uid)
  if given(d.time_limit) and given(job.time_limit) and d.time_limit > job.time_limit then
    return reject("more time costs more: cancel the job and submit it again")
  end
  return slurm.SUCCESS
end

return slurm.SUCCESS
