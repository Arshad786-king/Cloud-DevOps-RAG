# Jenkins and CI/CD

CI/CD means continuous integration and continuous delivery. Every code change
is built, tested and prepared for release automatically.

## CI and CD

- **Continuous integration (CI)** - merge often, build and test each change.
- **Continuous delivery (CD)** - every passing build can be released with one
  click.
- **Continuous deployment** - every passing build is released automatically.

## Why it matters

Manual releases are slow and easy to get wrong. Automation gives you:

- fast feedback on every commit;
- the same build steps for every developer;
- a test result that reviewers can trust;
- smaller releases, which are easier to roll back.

## Jenkins basics

Jenkins is an automation server. A **job** (or pipeline) runs a series of
steps. **Agents** are machines that run the work. The **controller** schedules
jobs and serves the web interface.

Jenkins is usually installed with Docker for local practice:

```bash
docker run -d --name jenkins -p 8080:8080 -p 50000:50000 \
  -v jenkins_home:/var/jenkins_home jenkins/jenkins:lts
```

Open `http://localhost:8080` and read the initial password from the container
log. This container is for learning only.

## A declarative pipeline

```groovy
pipeline {
    agent any

    environment {
        APP_ENV = 'test'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }
        stage('Install') {
            steps {
                sh 'python -m pip install -r requirements.txt'
            }
        }
        stage('Test') {
            steps {
                sh 'python -m pytest -q'
            }
        }
        stage('Build image') {
            steps {
                sh 'docker build -t my-app:$BUILD_NUMBER .'
            }
        }
        stage('Deploy to staging') {
            when {
                branch 'main'
            }
            steps {
                sh './deploy.sh staging'
            }
        }
    }

    post {
        always {
            cleanWs()
        }
        failure {
            echo 'Pipeline failed - check the logs'
        }
    }
}
```

The `Jenkinsfile` lives in the repository, so the pipeline changes together
with the code and is reviewed like code.

## Pipeline concepts

- **Stage** - a named group of steps shown in the UI.
- **Step** - one action, for example a shell command.
- **Agent** - where the stage runs.
- **Credentials** - secrets stored in Jenkins, referenced by id, never in the
  file.
- **Webhook** - tells Jenkins that a repository changed.

## Credentials

```groovy
withCredentials([string(credentialsId: 'registry-token', variable: 'TOKEN')]) {
    sh 'echo "$TOKEN" | docker login -u myuser --password-stdin'
}
```

Never print a credential. Never commit a credential. Mask it in logs.

## Tips for reliable pipelines

- Keep build steps in scripts that developers can run locally.
- Fail fast: run lint and unit tests before long builds.
- Make builds reproducible: pin tool and image versions.
- Archive test reports and build artefacts.
- Keep secrets out of the repository and out of console output.
- Agree on a rollback plan before you deploy.

## Other CI tools

GitHub Actions, GitLab CI, CircleCI and Azure Pipelines do the same job. The
concepts (stages, agents, credentials, artefacts) transfer directly.
