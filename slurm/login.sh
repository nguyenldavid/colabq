export SQUEUE_FORMAT="%.8i %.18j %.10T %.10M %.10l  %k"

case $- in *i*)
  if [ -t 0 ] && [ -t 1 ] && [ -O /var/lib/colabq ]; then
    if ! grep -qs '"auth"' "$HOME/.config/colabq/settings.json" ||
      grep -qs '"paused": "sign in"' /var/lib/colabq/watcher.json; then
      printf '\nJobs cannot start until you sign in to Colab. Sign in now? [Y/n] '
      if read -r colabq_answer; then
        case $colabq_answer in
          [Nn]*) echo 'Later: colabq login' ;;
          *) colabq login --file-keyring ;;
        esac
      fi
      unset colabq_answer
    fi
  fi ;;
esac
