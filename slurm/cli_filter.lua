local function quote(s)
  return "'" .. string.gsub(s, "'", "'\\''") .. "'"
end

function slurm_cli_setup_defaults(options, early)
  return slurm.SUCCESS
end

function slurm_cli_pre_submit(options, offset)
  if options["type"] ~= nil and options["type"] ~= "sbatch" then
    return slurm.SUCCESS
  end
  local json = slurm.json_cli_options(options)
  local pipe = io.popen("/usr/local/bin/colab-approve " .. quote(json), "r")
  local token = pipe:read("*l")
  pipe:close()
  if token == nil or string.sub(token, 1, 9) ~= "colab-ok:" then
    return slurm.ERROR
  end
  options["comment"] = token
  if not string.find(token, "^colab%-ok:[^:]*:%d+:%d:0:") then
    options["open-mode"] = "append"
  end
  return slurm.SUCCESS
end

function slurm_cli_post_submit(offset, job_id, step_id)
  return slurm.SUCCESS
end

return slurm.SUCCESS
