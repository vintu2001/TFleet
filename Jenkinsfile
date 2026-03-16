pipeline {
    agent { label 'gpu-node' }

    environment {
        CUDA_VISIBLE_DEVICES = '0'
        REGISTRY = 'registry.internal'
        IMAGE_NAME = 'tensorfleet'
    }

    options {
        timeout(time: 30, unit: 'MINUTES')
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    stages {
        stage('Build Docker Image') {
            steps {
                sh '''
                    docker build \
                        --build-arg BUILDKIT_INLINE_CACHE=1 \
                        --cache-from ${REGISTRY}/${IMAGE_NAME}:latest \
                        -t ${IMAGE_NAME}:${BUILD_NUMBER} \
                        -f docker/Dockerfile .
                '''
            }
        }

        stage('Unit Tests') {
            steps {
                sh '''
                    docker run --gpus all --rm \
                        -v ${WORKSPACE}/results:/results \
                        ${IMAGE_NAME}:${BUILD_NUMBER} \
                        tensorfleet_tests --gtest_output=xml:/results/test.xml
                '''
                sh '''
                    python3 - <<'PY'
import xml.etree.ElementTree as ET

tree = ET.parse('results/test.xml')
root = tree.getroot()
skipped = 0
for suite in root.findall('.//testsuite'):
    skipped += int(suite.attrib.get('skipped', '0'))
if skipped != 0:
    raise SystemExit(f"Unit tests contain skipped cases: {skipped}")
print('No skipped tests detected.')
PY
                '''
            }
            post {
                always {
                    junit 'results/test.xml'
                    archiveArtifacts artifacts: 'results/test.xml', allowEmptyArchive: true
                }
            }
        }

        stage('Performance Gate') {
            steps {
                sh '''
                    docker run --gpus all --rm \
                        ${IMAGE_NAME}:${BUILD_NUMBER} \
                        tensorfleet_bench --benchmark_format=json \
                        --benchmark_filter='BM_GEMM.*' > bench.json
                '''
                script {
                    def results = readJSON file: 'bench.json'
                    def thresholds = [
                        'BM_GEMM_FP32/1024': 500,
                        'BM_GEMM_FP32/2048': 3000,
                    ]
                    thresholds.each { name, limit ->
                        def bench = results.benchmarks.find { it.name == name }
                        if (bench && bench.real_time > limit) {
                            error "${name}: ${bench.real_time}us exceeds ${limit}us gate"
                        }
                    }
                }
                archiveArtifacts artifacts: 'bench.json'
            }
        }

        stage('Push Image') {
            when { branch 'main' }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'docker-registry',
                    usernameVariable: 'DOCKER_USER',
                    passwordVariable: 'DOCKER_PASS')]) {
                    sh '''
                        echo $DOCKER_PASS | docker login ${REGISTRY} -u $DOCKER_USER --password-stdin
                        docker tag ${IMAGE_NAME}:${BUILD_NUMBER} ${REGISTRY}/${IMAGE_NAME}:${BUILD_NUMBER}
                        docker tag ${IMAGE_NAME}:${BUILD_NUMBER} ${REGISTRY}/${IMAGE_NAME}:latest
                        docker push ${REGISTRY}/${IMAGE_NAME}:${BUILD_NUMBER}
                        docker push ${REGISTRY}/${IMAGE_NAME}:latest
                    '''
                }
            }
        }
    }

    post {
        always {
            sh 'docker rmi ${IMAGE_NAME}:${BUILD_NUMBER} || true'
        }
        failure {
            mail to: 'team@example.com',
                 subject: "TensorFleet Build #${BUILD_NUMBER} FAILED",
                 body: "Check: ${BUILD_URL}"
        }
    }
}
